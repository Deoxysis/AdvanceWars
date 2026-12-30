from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import torch
from aw_rl import ModelConfig, TrainConfig, Trainer
from aw_rl.train import cleanup_distributed


STAGE_PRESETS: Dict[str, dict] = {
    # Stage 1: Micro-map tactics bootcamp (8x8 & 10x10 -> dynamic 10x10 canvas, Andy vs Andy)
    # Target: >90% win rate vs GreedyBot (~1 Kaggle T4 x2 session)
    "stage1": {
        "map_stage": 1,
        "co_mode": "andy",
        "days_limit": 25,
        "randomize_rules": False,
        "num_envs": 64,
        "steps_per_env": 256,
        "minibatch_size": 256,
        "self_frac": 0.50,
        "pfsp_frac": 0.25,
        "greedy_frac": 0.25,
        "total_updates": 800,
        "lr": 3e-4,
        "min_lr": 1.5e-4,
        "ent_coef": 0.015,
        "ent_coef_end": 0.008,
        "shaping_alpha_start": 1.0,
        "shaping_alpha_end": 0.25,
        "league_save_every": 20,
        "eval_every": 25,
        "eval_games": 12,
    },
    # Stage 2: Macro economy & medium maps (up to 16x16, 6 core COs, dynamic match-rule randomization)
    # Target: strong multi-map macro & power timing (~1-2 Kaggle T4 x2 sessions)
    "stage2": {
        "map_stage": 2,
        "co_mode": "core",
        "days_limit": 35,
        "randomize_rules": True,
        "variant_rules_prob": 0.25,
        "num_envs": 64,
        "steps_per_env": 256,
        "minibatch_size": 256,
        "self_frac": 0.50,
        "pfsp_frac": 0.375,
        "greedy_frac": 0.125,
        "total_updates": 1200,
        "lr": 2e-4,
        "min_lr": 8e-5,
        "ent_coef": 0.010,
        "ent_coef_end": 0.005,
        "shaping_alpha_start": 0.25,
        "shaping_alpha_end": 0.05,
        "league_save_every": 25,
        "eval_every": 30,
        "eval_games": 14,
    },
    # Stage 3: Full 28-CO league & full AWBW Live League map pool + dynamic challenger settings
    # minibatch_size=128 per T4 (=256 effective DDP batch) keeps peak VRAM safe on large (~28x24..36x36) maps
    "stage3": {
        "map_stage": 3,
        "co_mode": "all_28",
        "days_limit": 45,
        "randomize_rules": True,
        "variant_rules_prob": 0.30,
        "num_envs": 64,
        "steps_per_env": 256,
        "minibatch_size": 128,
        "self_frac": 0.4375,
        "pfsp_frac": 0.50,
        "greedy_frac": 0.0625,
        "total_updates": 2000,
        "lr": 1.5e-4,
        "min_lr": 3e-5,
        "ent_coef": 0.008,
        "ent_coef_end": 0.003,
        "shaping_alpha_start": 0.05,
        "shaping_alpha_end": 0.0,
        "league_save_every": 25,
        "eval_every": 40,
        "eval_games": 16,
    },
}


def detect_kaggle() -> bool:
    return Path("/kaggle/working").exists()


def find_latest_checkpoint(save_dir: Path) -> Optional[Path]:
    local = save_dir / "latest.pt"
    if local.exists():
        return local
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        matches = sorted(kaggle_in.glob("**/latest.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if matches:
            return matches[0]
    return None


def peek_model_cfg(ckpt_path: Path) -> ModelConfig:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return ModelConfig.from_dict(ckpt["model_cfg"])


def parse_args() -> argparse.Namespace:
    on_kaggle = detect_kaggle()
    default_save = "/kaggle/working/aw_run" if on_kaggle else "runs/aw_ppo"
    # 590 min (~9.83h) training loop -> ~9.92-9.98h total billed Kaggle session
    # after clone/compile/final checkpoint flush, fitting 3 full runs under the 30h weekly quota.
    default_wall = 590.0 if on_kaggle else 0.0

    p = argparse.ArgumentParser(description="Chained 3-stage brute-force Advance Wars RL trainer")
    p.add_argument("--stage", choices=list(STAGE_PRESETS.keys()), default="stage1", help="Curriculum stage preset")
    p.add_argument("--save-dir", type=str, default=default_save, help="Output directory for checkpoints/replays")
    p.add_argument(
        "--resume",
        type=str,
        default="auto",
        help="Path to latest.pt to resume exact stage, 'auto' (checks save-dir & /kaggle/input), or 'none'",
    )
    p.add_argument(
        "--transfer",
        type=str,
        default="",
        help="Path to previous stage's best.pt/latest.pt to transfer weights into a fresh stage & league",
    )
    p.add_argument("--updates", type=int, default=0, help="Override total_updates for this stage")
    p.add_argument("--num-envs", type=int, default=0, help="Override parallel VecEnv count per rank")
    p.add_argument("--minibatch-size", type=int, default=0, help="Override PPO minibatch_size per rank")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 4), help="Total OpenMP threads across ranks")
    p.add_argument("--capture-limit", type=int, default=0, help="Optional fixed AWBW capture limit (0=auto/randomized)")
    p.add_argument("--no-randomize-rules", action="store_true", help="Disable match-rule domain randomization")
    p.add_argument("--max-wall-minutes", type=float, default=default_wall, help="Clean stop before quota/timeout")
    p.add_argument("--checkpoint-every-min", type=float, default=25.0, help="Minutes between latest.pt saves")
    p.add_argument("--channels", type=int, default=128, help="ResNet width (only used on fresh init)")
    p.add_argument("--res-blocks", type=int, default=6, help="FiLM ResBlock count (only used on fresh init)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-cpu", action="store_true", help="Allow CPU execution on Kaggle without failing fast")
    p.add_argument("--smoke", action="store_true", help="Fast 2-update local sanity check")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Guard against accidentally burning Kaggle quota on CPU (or a +cpu torch wheel)
    if detect_kaggle() and not args.smoke and not args.allow_cpu and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is NOT available on Kaggle (torch="
            f"{torch.__version__}, cuda={torch.version.cuda}). "
            "Enable Settings -> Accelerator -> GPU T4 x2 and use Kaggle's CUDA Python "
            "(avoid running under a +cpu uv venv). Pass --allow-cpu to override."
        )

    preset = dict(STAGE_PRESETS[args.stage])
    preset["save_dir"] = args.save_dir
    preset["num_threads"] = args.threads
    preset["capture_limit"] = args.capture_limit
    preset["max_wall_minutes"] = args.max_wall_minutes
    preset["checkpoint_every_min"] = args.checkpoint_every_min
    preset["seed"] = args.seed

    if args.updates > 0:
        preset["total_updates"] = args.updates
    if args.num_envs > 0:
        preset["num_envs"] = args.num_envs
    if args.minibatch_size > 0:
        preset["minibatch_size"] = args.minibatch_size
    if args.no_randomize_rules:
        preset["randomize_rules"] = False

    mcfg = ModelConfig(channels=args.channels, num_res_blocks=args.res_blocks)
    if args.smoke:
        preset.update(
            num_envs=8,
            steps_per_env=32,
            total_updates=2,
            ppo_epochs=1,
            minibatch_size=64,
            league_save_every=1,
            eval_every=2,
            eval_games=2,
            max_wall_minutes=0.0,
        )
        mcfg = ModelConfig(channels=64, num_res_blocks=2, cond_dim=64)

    save_dir = Path(args.save_dir)
    resume_path: Optional[Path] = None
    transfer_path: Optional[Path] = Path(args.transfer) if args.transfer else None

    if transfer_path is not None:
        if not transfer_path.exists():
            raise FileNotFoundError(f"--transfer checkpoint not found: {transfer_path}")
        mcfg = peek_model_cfg(transfer_path)
    elif args.resume != "none":
        if args.resume == "auto":
            resume_path = find_latest_checkpoint(save_dir)
        else:
            resume_path = Path(args.resume)
            if not resume_path.exists():
                raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
        if resume_path is not None:
            mcfg = peek_model_cfg(resume_path)

    tcfg = TrainConfig(**preset)
    trainer = Trainer(tcfg, mcfg)

    try:
        if transfer_path is not None:
            if trainer.is_main:
                print(f"[INFO] Transferring model weights from {transfer_path} into fresh {args.stage}...", flush=True)
            trainer.transfer_from(transfer_path)
        elif resume_path is not None:
            if trainer.is_main:
                print(f"[INFO] Resuming {args.stage} from {resume_path}...", flush=True)
            trainer.load_checkpoint(resume_path, weights_only_transfer=False)
            if trainer.is_main:
                print(
                    f"[INFO] Restored update={trainer.update_idx}/{tcfg.total_updates}, "
                    f"steps={trainer.global_steps:,}, league={len(trainer.league)}, "
                    f"best_greedy_wr={trainer.best_greedy_wr:.3f}",
                    flush=True,
                )
        else:
            if trainer.is_main:
                print(
                    f"[INFO] Starting fresh {args.stage} in {save_dir} on {trainer.device} "
                    f"(world_size={trainer.world_size})...",
                    flush=True,
                )

        trainer.train()
        if trainer.is_main:
            print(f"[DONE] Saved latest checkpoint to {save_dir / 'latest.pt'}", flush=True)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
