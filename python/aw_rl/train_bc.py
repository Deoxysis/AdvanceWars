#!/usr/bin/env python3
"""Multi-GPU DDP Behavioral Cloning (BC) trainer for AdvanceWarsNet.

Reads compact size-bucketed `.npz` shards created by `scripts/build_bc_dataset.py`,
unpacks `(B, 8, H, W) uint8 -> (B, 62, H, W) float32` directly on GPU (~0.1 ms/batch),
trains masked policy cross-entropy (with legal-only label smoothing so entropy stays
RL-friendly) + value head MSE against turn-discounted win/loss targets, runs canary
evaluations against `GreedyBot` on full-size AWBW maps, and saves a drop-in
`best_bc.pt` checkpoint compatible with `scripts/run_kaggle.py --stage stage3 --transfer`.

Examples:
    # Local smoke test
    uv run python scripts/train_bc.py --data-dir data/bc_dataset --epochs 2 --batch-size 64 --eval-every 0

    # Kaggle GPU T4 x2 DDP
    torchrun --standalone --nproc_per_node=2 scripts/train_bc.py \
        --data-dir /kaggle/input/<your-bc-dataset-slug> \
        --save-dir /kaggle/working/aw_bc \
        --epochs 12 --batch-size 128 --lr 3e-4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from aw_rl.league import COSampler
from aw_rl.maps import get_curriculum_maps, get_eval_maps
from aw_rl.model import AdvanceWarsNet, ModelConfig
from aw_rl.train import (
    cleanup_distributed,
    evaluate_vs_greedy,
    init_distributed,
)

OBS_CHANNELS = 62
NON_SPATIAL_DIM = 17


# ---------------------------------------------------------------------------
# Fast Vectorized GPU Unpacker: (B, 8, H, W) uint8 -> (B, 62, H, W) float32
# ---------------------------------------------------------------------------
def unpack_obs_torch(
    grid: torch.Tensor,     # (B, 8, H, W) uint8
    sel: torch.Tensor,      # (B, 2) int16
    scalars: torch.Tensor,  # (B, 4) float16 [weather_id, day_norm, inc_me, inc_opp]
) -> torch.Tensor:
    """Reconstructs exact (B, 62, H, W) float32 AdvanceWarsEnv observation on GPU/CPU."""
    B, _, H, W = grid.shape
    dev = grid.device
    obs = torch.zeros((B, OBS_CHANNELS, H, W), dtype=torch.float32, device=dev)

    terr = grid[:, 0].long()
    valid = (terr < 18)
    valid_f = valid.float()
    obs[:, 0] = valid_f

    # ch 1..18: terrain one-hot (zero outside valid bounds)
    terr_safe = terr.clamp(0, 17)
    terr_oh = F.one_hot(terr_safe, num_classes=18).permute(0, 3, 1, 2).float()
    obs[:, 1:19] = terr_oh * valid_f.unsqueeze(1)

    # ch 19..21: property owner (1=neutral, 2=me, 3=opp)
    po = grid[:, 1]
    obs[:, 19] = (po == 1).float()
    obs[:, 20] = (po == 2).float()
    obs[:, 21] = (po == 3).float()

    # ch 22..23: capture progress (/20) & live silo
    cap_silo = grid[:, 2]
    obs[:, 22] = (cap_silo & 0x7F).float() * (1.0 / 20.0)
    obs[:, 23] = ((cap_silo >> 7) & 1).float()

    # ch 24..47: unit one-hot (22) + unit owner me/opp (2)
    u_code = grid[:, 3].long()
    is_me = (u_code >= 1) & (u_code <= 22)
    is_opp = (u_code >= 33) & (u_code <= 54)
    has_u = is_me | is_opp
    u_idx = torch.where(is_me, u_code - 1, torch.where(is_opp, u_code - 33, torch.zeros_like(u_code)))
    u_oh = F.one_hot(u_idx, num_classes=22).permute(0, 3, 1, 2).float()
    obs[:, 24:46] = u_oh * has_u.unsqueeze(1).float()
    obs[:, 46] = is_me.float()
    obs[:, 47] = is_opp.float()

    # ch 48..50: HP (/100), ammo (/255), fuel (/255)
    obs[:, 48] = grid[:, 4].float() * 0.01
    obs[:, 49] = grid[:, 5].float() * (1.0 / 255.0)
    obs[:, 50] = grid[:, 6].float() * (1.0 / 255.0)

    # ch 51..53: ready, submerged, cargo (/2)
    flags = grid[:, 7]
    obs[:, 51] = (flags & 1).float()
    obs[:, 52] = ((flags >> 1) & 1).float()
    obs[:, 53] = ((flags >> 2) & 3).float() * 0.5

    # ch 54..55: selected_actor / selected_dest
    sel_l = sel.long()
    b_idx = torch.arange(B, device=dev)
    for k, ch in ((0, 54), (1, 55)):
        idx_k = sel_l[:, k]
        ok = (idx_k >= 0) & (idx_k < H * W)
        if ok.any():
            bi = b_idx[ok]
            ti = idx_k[ok]
            obs[bi, ch, ti // W, ti % W] = 1.0

    # ch 56..61: weather one-hot (3) + day_norm + inc_me + inc_opp (masked to valid tiles)
    sc = scalars.float()
    w_id = sc[:, 0].round().long().clamp(0, 2)
    w_oh = F.one_hot(w_id, num_classes=3).float().view(B, 3, 1, 1)
    obs[:, 56:59] = w_oh * valid_f.unsqueeze(1)
    obs[:, 59] = sc[:, 1].view(B, 1, 1) * valid_f
    obs[:, 60] = sc[:, 2].view(B, 1, 1) * valid_f
    obs[:, 61] = sc[:, 3].view(B, 1, 1) * valid_f
    return obs


def unpack_mask_numpy(mask_bits: np.ndarray, action_dim: int) -> np.ndarray:
    """Unpacks bit-packed `(N, ceil(action_dim/8))` uint8 array to `(N, action_dim)` uint8."""
    return np.unpackbits(mask_bits, axis=1)[:, :action_dim]


# ---------------------------------------------------------------------------
# Masked Policy Cross-Entropy (Legal-Only Label Smoothing) + Value Loss
# ---------------------------------------------------------------------------
def compute_bc_losses(
    logits: torch.Tensor,          # (B, A)
    values: torch.Tensor,          # (B,)
    mask: torch.Tensor,            # (B, A) uint8/bool
    action: torch.Tensor,          # (B,) int64
    v_target: torch.Tensor,        # (B,) float32
    weight: torch.Tensor,          # (B,) float32
    label_smoothing: float = 0.02,
    vf_coef: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (total_loss, policy_loss, value_loss, entropy_mean, correct_mask)."""
    logits_f = logits.float()
    mask_b = mask > 0
    masked_logits = logits_f.masked_fill(~mask_b, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = log_probs.exp()

    nll_expert = -log_probs.gather(1, action.unsqueeze(1)).squeeze(1)

    if label_smoothing > 0.0:
        mask_f = mask_b.float()
        legal_cnt = mask_f.sum(dim=-1).clamp(min=1.0)
        nll_uniform = -(log_probs * mask_f).sum(dim=-1) / legal_cnt
        pi_per_sample = (1.0 - label_smoothing) * nll_expert + label_smoothing * nll_uniform
    else:
        pi_per_sample = nll_expert

    v_per_sample = 0.5 * (values.float() - v_target.float()).pow(2)

    w_norm = weight.float() / weight.float().mean().clamp(min=1e-6)
    pi_loss = (pi_per_sample * w_norm).mean()
    v_loss = (v_per_sample * w_norm).mean()
    total_loss = pi_loss + vf_coef * v_loss

    with torch.no_grad():
        ent = -(probs * torch.where(mask_b, log_probs, torch.zeros_like(log_probs))).sum(dim=-1).mean()
        preds = masked_logits.argmax(dim=-1)
        correct = (preds == action)

    return total_loss, pi_loss, v_loss, ent, correct


# ---------------------------------------------------------------------------
# Shard Loader & Size-Bucketed Minibatch Iterator (DDP-Synchronized)
# ---------------------------------------------------------------------------
def locate_dataset_dir(arg_dir: str) -> Path:
    if arg_dir and arg_dir != "auto":
        p = Path(arg_dir)
        if (p / "dataset_meta.json").exists():
            return p
        # Check one level deeper (common with Kaggle dataset zip extraction)
        matches = sorted(p.glob("**/dataset_meta.json"))
        if matches:
            return matches[0].parent
        raise FileNotFoundError(f"dataset_meta.json not found under {p}")

    for base in (ROOT / "data" / "bc_dataset", Path("/kaggle/input")):
        if not base.exists():
            continue
        if (base / "dataset_meta.json").exists():
            return base
        matches = sorted(base.glob("**/dataset_meta.json"))
        if matches:
            return matches[0].parent
    raise FileNotFoundError("Could not auto-locate dataset_meta.json; pass --data-dir explicitly.")


def load_shard(shard_path: Path, action_dim: int) -> Dict[str, np.ndarray]:
    with np.load(shard_path) as z:
        return {
            "grid": z["grid"],
            "sel": z["sel"],
            "scalars": z["scalars"],
            "gfeat": z["gfeat"],
            "co_ids": z["co_ids"],
            "phase": z["phase"],
            "mask": unpack_mask_numpy(z["mask_bits"], action_dim),
            "action": z["action"],
            "value": z["value"],
            "weight": z["weight"],
        }


def iter_shard_batches(
    shard: Dict[str, np.ndarray],
    batch_size: int,
    rng: Optional[np.random.Generator],
    rank: int,
    world_size: int,
    drop_last_for_ddp: bool = True,
):
    """Yields DDP-sharded minibatches from one uniform-canvas shard."""
    n = len(shard["action"])
    order = rng.permutation(n) if rng is not None else np.arange(n)

    # Make total count divisible by world_size so all ranks run identical step counts
    per_rank = n // world_size
    if per_rank == 0:
        return
    start_r = rank * per_rank
    idx_r = order[start_r : start_r + per_rank]

    n_batches = per_rank // batch_size if drop_last_for_ddp else math.ceil(per_rank / batch_size)
    for bi in range(n_batches):
        mb = idx_r[bi * batch_size : (bi + 1) * batch_size]
        if len(mb) == 0:
            continue
        yield {k: v[mb] for k, v in shard.items()}


def save_bc_checkpoint(
    path: Path,
    model: AdvanceWarsNet,
    epoch: int,
    val_loss: float,
    val_acc: float,
    greedy_wr: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "model_cfg": model.cfg.to_dict(),
        "model_state": model.state_dict(),
        "bc_epoch": epoch,
        "bc_val_loss": val_loss,
        "bc_val_acc": val_acc,
        "greedy_wr": greedy_wr,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_epoch(
    ddp_model: nn.Module,
    raw_model: AdvanceWarsNet,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: torch.amp.GradScaler,
    shards_meta: List[dict],
    split_dir: Path,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    label_smoothing: float,
    vf_coef: float,
    max_grad_norm: float,
    rank: int,
    world_size: int,
    epoch_seed: int,
    is_train: bool,
    grad_accum: int = 1,
) -> Dict[str, float]:
    if is_train:
        ddp_model.train()
    else:
        ddp_model.eval()

    # Shared shard order across ranks so every rank processes matching canvas shapes in lockstep
    shard_rng = np.random.default_rng(epoch_seed) if is_train else None
    shard_order = shard_rng.permutation(len(shards_meta)).tolist() if shard_rng is not None else list(range(len(shards_meta)))

    # Accumulators: [n_samples, pi_loss_sum, v_loss_sum, ent_sum, correct_sum, p0_c, p0_n, p1_c, p1_n, p2_c, p2_n, p3_c, p3_n]
    acc = torch.zeros(13, dtype=torch.float64, device=device)

    if is_train and optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    micro_step = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for s_pos, s_idx in enumerate(shard_order):
            smeta = shards_meta[s_idx]
            shard = load_shard(split_dir / smeta["file"], int(smeta["action_dim"]))
            batch_rng = np.random.default_rng(epoch_seed + 1009 * s_pos + 17) if is_train else None

            for mb in iter_shard_batches(
                shard,
                batch_size=batch_size,
                rng=batch_rng,
                rank=rank,
                world_size=world_size,
                drop_last_for_ddp=is_train,
            ):
                b_grid = torch.from_numpy(mb["grid"]).to(device, non_blocking=True)
                b_sel = torch.from_numpy(mb["sel"]).to(device, non_blocking=True)
                b_sc = torch.from_numpy(mb["scalars"]).to(device, non_blocking=True)
                b_obs = unpack_obs_torch(b_grid, b_sel, b_sc)

                b_gf = torch.from_numpy(mb["gfeat"]).to(device, dtype=torch.float32, non_blocking=True)
                b_co = torch.from_numpy(mb["co_ids"]).to(device, dtype=torch.long, non_blocking=True)
                b_ph = torch.from_numpy(mb["phase"]).to(device, dtype=torch.long, non_blocking=True)
                b_mk = torch.from_numpy(mb["mask"]).to(device, non_blocking=True)
                b_act = torch.from_numpy(mb["action"]).to(device, dtype=torch.long, non_blocking=True)
                b_val = torch.from_numpy(mb["value"]).to(device, dtype=torch.float32, non_blocking=True)
                b_w = torch.from_numpy(mb["weight"]).to(device, dtype=torch.float32, non_blocking=True)

                with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    logits, values = ddp_model(b_obs, b_gf, b_co, b_ph)

                loss, pi_loss, v_loss, ent, correct = compute_bc_losses(
                    logits=logits,
                    values=values,
                    mask=b_mk,
                    action=b_act,
                    v_target=b_val,
                    weight=b_w,
                    label_smoothing=label_smoothing if is_train else 0.0,
                    vf_coef=vf_coef,
                )

                if is_train and optimizer is not None:
                    scaler.scale(loss / grad_accum).backward()
                    micro_step += 1
                    if micro_step % grad_accum == 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(raw_model.parameters(), max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                bs = float(b_act.shape[0])
                acc[0] += bs
                acc[1] += float(pi_loss.item()) * bs
                acc[2] += float(v_loss.item()) * bs
                acc[3] += float(ent.item()) * bs
                acc[4] += float(correct.sum().item())
                for p_id in range(4):
                    pm = (b_ph == p_id)
                    pn = int(pm.sum().item())
                    if pn > 0:
                        acc[5 + 2 * p_id] += float(correct[pm].sum().item())
                        acc[6 + 2 * p_id] += float(pn)

        if is_train and optimizer is not None and (micro_step % grad_accum != 0):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(raw_model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)

    tot = max(1.0, float(acc[0].item()))
    out = {
        "samples": tot,
        "pi_loss": float(acc[1].item()) / tot,
        "v_loss": float(acc[2].item()) / tot,
        "loss": (float(acc[1].item()) + vf_coef * float(acc[2].item())) / tot,
        "entropy": float(acc[3].item()) / tot,
        "acc": float(acc[4].item()) / tot,
    }
    for p_id in range(4):
        pn = float(acc[6 + 2 * p_id].item())
        out[f"acc_p{p_id}"] = (float(acc[5 + 2 * p_id].item()) / pn) if pn > 0 else float("nan")
    return out


def parse_args() -> argparse.Namespace:
    on_kaggle = Path("/kaggle/working").exists()
    ap = argparse.ArgumentParser(description="Multi-GPU DDP Behavioral Cloning trainer for AdvanceWarsNet")
    ap.add_argument("--data-dir", type=str, default="auto", help="BC dataset dir containing dataset_meta.json")
    ap.add_argument("--save-dir", type=str, default="/kaggle/working/aw_bc" if on_kaggle else "runs/aw_bc")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional starting .pt checkpoint (e.g. Stage 2 best.pt)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128, help="Per-GPU minibatch size (256 effective on T4 x2)")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.02, help="Legal-action-only label smoothing")
    ap.add_argument("--vf-coef", type=float, default=0.5, help="Value head MSE weight")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--res-blocks", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2, help="Run GreedyBot eval on AWBW maps every N epochs (0=off)")
    ap.add_argument("--eval-games", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-cpu", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    on_kaggle = Path("/kaggle/working").exists()
    if on_kaggle and not args.allow_cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available on Kaggle! Enable Settings -> Accelerator -> GPU T4 x2.")

    rank, local_rank, world_size = init_distributed()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    torch.manual_seed(args.seed + rank * 997)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed + rank * 997)
    np.random.seed(args.seed + rank * 997)

    data_dir = locate_dataset_dir(args.data_dir)
    meta = json.loads((data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    train_shards = meta.get("train_shards") or []
    val_shards = meta.get("val_shards") or []
    if not train_shards:
        raise RuntimeError(f"No train shards found in {data_dir / 'dataset_meta.json'}")

    save_dir = Path(args.save_dir)
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[BC INIT] data={data_dir} | train_shards={len(train_shards)} | val_shards={len(val_shards)} | "
            f"total_samples={meta.get('total_samples', 0):,} | device={device} (world_size={world_size})",
            flush=True,
        )
    if world_size > 1:
        dist.barrier()

    # Initialize AdvanceWarsNet (optionally from an existing RL/BC checkpoint)
    if args.init_ckpt:
        ckpt = torch.load(Path(args.init_ckpt), map_location="cpu", weights_only=False)
        mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
        model = AdvanceWarsNet(mcfg).to(device)
        model.load_state_dict(ckpt["model_state"])
        if is_main:
            print(f"[BC INIT] Loaded starting weights from {args.init_ckpt}", flush=True)
    else:
        mcfg = ModelConfig(channels=args.channels, num_res_blocks=args.res_blocks)
        model = AdvanceWarsNet(mcfg).to(device)

    if world_size > 1:
        ddp_model: nn.Module = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
    else:
        ddp_model = model

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Full-size AWBW maps for canary eval (excluding micro_8x8 / twin_roads_10x10!)
    eval_maps: List = []
    co_sampler = COSampler(mode="all_28")
    if is_main and args.eval_every > 0:
        ood = get_eval_maps()
        s3 = [m for m in get_curriculum_maps(max_stage=3, include_rot180=False) if m.height >= 12 or m.width >= 12]
        eval_maps = ood if ood else s3

    best_val_loss = float("inf")
    best_greedy_wr = -1.0
    metrics_path = save_dir / "bc_metrics.jsonl"

    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.monotonic()
            # Cosine LR decay across epochs
            prog = (epoch - 1) / max(1, args.epochs - 1) if args.epochs > 1 else 1.0
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            tr = run_epoch(
                ddp_model=ddp_model,
                raw_model=model,
                optimizer=optimizer,
                scaler=scaler,
                shards_meta=train_shards,
                split_dir=data_dir / "train",
                batch_size=args.batch_size,
                device=device,
                use_amp=use_amp,
                label_smoothing=args.label_smoothing,
                vf_coef=args.vf_coef,
                max_grad_norm=args.max_grad_norm,
                rank=rank,
                world_size=world_size,
                epoch_seed=args.seed + epoch * 10007,
                is_train=True,
                grad_accum=args.grad_accum,
            )

            va = None
            if val_shards:
                va = run_epoch(
                    ddp_model=ddp_model,
                    raw_model=model,
                    optimizer=None,
                    scaler=scaler,
                    shards_meta=val_shards,
                    split_dir=data_dir / "val",
                    batch_size=args.batch_size,
                    device=device,
                    use_amp=use_amp,
                    label_smoothing=0.0,
                    vf_coef=args.vf_coef,
                    max_grad_norm=args.max_grad_norm,
                    rank=rank,
                    world_size=world_size,
                    epoch_seed=args.seed,
                    is_train=False,
                )

            eval_stats = {}
            if args.eval_every > 0 and (epoch % args.eval_every == 0 or epoch == args.epochs):
                if is_main and eval_maps:
                    ev_rng = np.random.default_rng(args.seed + epoch * 31)
                    order = ev_rng.permutation(len(eval_maps)).tolist()
                    chosen = [eval_maps[i] for i in order[: max(1, min(len(eval_maps), args.eval_games))]]
                    eval_stats = evaluate_vs_greedy(
                        model,
                        chosen,
                        co_sampler,
                        device,
                        games=args.eval_games,
                        days_limit=45,
                        capture_limit=0,
                        seed=args.seed + epoch * 131,
                        replay_path=save_dir / "replays" / f"bc_ep_{epoch:03d}.html",
                    )
                if world_size > 1:
                    dist.barrier()

            dt = time.monotonic() - t0
            if is_main:
                v_loss_metric = va["loss"] if va else tr["loss"]
                v_acc_metric = va["acc"] if va else tr["acc"]
                g_wr = float(eval_stats.get("greedy_wr", -1.0))

                save_bc_checkpoint(save_dir / "latest_bc.pt", model, epoch, v_loss_metric, v_acc_metric, g_wr)
                if v_loss_metric < best_val_loss:
                    best_val_loss = v_loss_metric
                    save_bc_checkpoint(save_dir / "best_bc.pt", model, epoch, v_loss_metric, v_acc_metric, g_wr)
                if g_wr >= 0.0 and g_wr >= best_greedy_wr:
                    best_greedy_wr = g_wr
                    save_bc_checkpoint(save_dir / "best_eval_bc.pt", model, epoch, v_loss_metric, v_acc_metric, g_wr)

                row = {
                    "epoch": epoch,
                    "sec": dt,
                    "lr": lr_now,
                    "train": tr,
                    "val": va,
                    "eval": eval_stats,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")

                va_txt = (
                    f" | val_pi={va['pi_loss']:.3f} val_v={va['v_loss']:.4f} "
                    f"val_acc={va['acc']*100:.1f}% "
                    f"(P0:{va['acc_p0']*100:.0f}% P1:{va['acc_p1']*100:.0f}% "
                    f"P2:{va['acc_p2']*100:.0f}% P3:{va['acc_p3']*100:.0f}%)"
                    if va
                    else ""
                )
                ev_txt = (
                    f" | EvalGreedy={eval_stats['greedy_wr']*100:.1f}% (avgDay={eval_stats['greedy_avg_days']:.1f})"
                    if eval_stats
                    else ""
                )
                print(
                    f"[BC Ep {epoch:2d}/{args.epochs}] {dt:5.1f}s lr={lr_now:.1e} | "
                    f"tr_pi={tr['pi_loss']:.3f} tr_v={tr['v_loss']:.4f} "
                    f"tr_acc={tr['acc']*100:.1f}% ent={tr['entropy']:.3f}{va_txt}{ev_txt}",
                    flush=True,
                )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
