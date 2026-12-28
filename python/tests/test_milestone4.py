from __future__ import annotations

import time
import numpy as np
import torch

import aw_sim
from aw_rl import AdvanceWarsNet, ModelConfig, get_map


def collect_all_5_phases():
    """Steers a real env to gather one authentic observation from each of the 5 phases."""
    spec = get_map("silo_valley_14x14")
    md = spec.to_cpp()
    # Add an Infantry directly on the Silo at (5, 4) so we hit Phase 4 cleanly
    md.add_unit(5, 4, 0, 0, 100)
    env = aw_sim.AdvanceWarsEnv()
    env.reset(md, 0, 1)

    samples = {}

    def snap():
        obs, gfeat, co_ids, phase, mask = env.observe()
        if phase not in samples:
            samples[phase] = (obs, gfeat, co_ids, phase, mask)

    # Phase 0: SELECT_ACTOR
    snap()
    # Select Base at (0, 1) -> Phase 1: BUILD_UNIT
    env.step(0 * 20 + 1)
    snap()
    env.step(0)  # Build Infantry -> back to Phase 0

    # Select Infantry on Silo at (5, 4) -> Phase 2: SELECT_DEST
    env.step(5 * 20 + 4)
    snap()
    # Stay on (5, 4) -> Phase 3: SELECT_ORDER (has WAIT + LAUNCH_SILO)
    env.step(5 * 20 + 4)
    snap()
    # Launch Silo -> Phase 4: SILO_TARGET
    env.step(aw_sim.ORD_LAUNCH_SILO)
    snap()

    assert set(samples.keys()) == {0, 1, 2, 3, 4}, f"Missing phases: {samples.keys()}"
    ordered = [samples[p] for p in range(5)]
    obs = torch.from_numpy(np.stack([s[0] for s in ordered]))
    gfeat = torch.from_numpy(np.stack([s[1] for s in ordered]))
    co_ids = torch.from_numpy(np.stack([s[2] for s in ordered])).long()
    phase = torch.tensor([s[3] for s in ordered], dtype=torch.long)
    mask = torch.from_numpy(np.stack([s[4] for s in ordered]))
    return obs, gfeat, co_ids, phase, mask


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig()
    model = AdvanceWarsNet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | AdvanceWarsNet params: {n_params:,}")

    # 1. All-5-phase masking, legality & gradient check
    obs, gfeat, co_ids, phase, mask = [t.to(device) for t in collect_all_5_phases()]
    logits, value = model(obs, gfeat, co_ids, phase)
    assert logits.shape == (5, aw_sim.ACTION_DIM)
    assert value.shape == (5,)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()

    # Check illegal actions have strictly 0 probability
    mask_bool = mask.bool()
    probs = torch.softmax(logits.float().masked_fill(~mask_bool, -1e9), dim=-1)
    assert probs[~mask_bool].max().item() == 0.0
    assert torch.allclose(probs[mask_bool].sum(), torch.tensor(5.0, device=device), atol=1e-5)

    # Sample 50 times across all 5 phases -> every sampled action must be legal
    for _ in range(50):
        act, lp, ent, val = model.get_action_and_value(obs, gfeat, co_ids, phase, mask)
        assert mask_bool[torch.arange(5, device=device), act].all()
        assert torch.isfinite(lp).all() and torch.isfinite(ent).all() and (ent >= -1e-6).all()

    # Backward pass checking every trainable parameter receives finite grads
    model.zero_grad(set_to_none=True)
    act, lp, ent, val = model.get_action_and_value(obs, gfeat, co_ids, phase, mask)
    loss = -lp.mean() - 0.01 * ent.mean() + 0.5 * (val ** 2).mean()
    loss.backward()

    zero_grad_params = []
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if p.grad.abs().sum().item() == 0.0:
            zero_grad_params.append(name)
    # Note: film.bias/weight receive non-zero grads through gn2(h) even at zero init!
    assert len(zero_grad_params) == 0, f"Unexpected zero grads: {zero_grad_params}"
    print("[PASS] All 5 phases, strict action masking & full gradient flow verified.")

    # 2. AMP FP16 stability + throughput & VRAM profile (batch=256 PPO minibatch)
    bsz = 256 if device.type == "cuda" else 32
    b_obs = obs.repeat((bsz + 4) // 5, 1, 1, 1)[:bsz]
    b_gfeat = gfeat.repeat((bsz + 4) // 5, 1)[:bsz]
    b_co = co_ids.repeat((bsz + 4) // 5, 1)[:bsz]
    b_ph = phase.repeat((bsz + 4) // 5)[:bsz]
    b_mask = mask.repeat((bsz + 4) // 5, 1)[:bsz]

    use_amp = device.type == "cuda"
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    # Warmup
    with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
        _, lp, ent, val = model.get_action_and_value(b_obs, b_gfeat, b_co, b_ph, b_mask)
    (-lp.mean() + 0.5 * val.pow(2).mean()).backward()
    model.zero_grad(set_to_none=True)

    iters = 20 if use_amp else 5
    if use_amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            act, lp, ent, val = model.get_action_and_value(b_obs, b_gfeat, b_co, b_ph, b_mask)
            loss = -lp.mean() - 0.01 * ent.mean() + 0.5 * val.pow(2).mean()
        assert torch.isfinite(loss).item()
        loss.backward()
        model.zero_grad(set_to_none=True)
    if use_amp:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    sps = (iters * bsz) / dt
    vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if use_amp else 0.0
    print(f"[BENCH] Train fwd+bwd (B={bsz}, amp={use_amp}): {sps:,.0f} samples/sec | Peak VRAM: {vram_mb:.1f} MB")

    # 3. Inference batch throughput (rollout collection: B=64)
    model.eval()
    i_bsz = 64
    i_obs = b_obs[:i_bsz] if bsz >= i_bsz else obs.repeat(13, 1, 1, 1)[:i_bsz]
    i_gf = b_gfeat[:i_bsz] if bsz >= i_bsz else gfeat.repeat(13, 1)[:i_bsz]
    i_co = b_co[:i_bsz] if bsz >= i_bsz else co_ids.repeat(13, 1)[:i_bsz]
    i_ph = b_ph[:i_bsz] if bsz >= i_bsz else phase.repeat(13)[:i_bsz]
    i_mk = b_mask[:i_bsz] if bsz >= i_bsz else mask.repeat(13, 1)[:i_bsz]

    with torch.no_grad():
        if use_amp:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                model.get_action_and_value(i_obs, i_gf, i_co, i_ph, i_mk)
        if use_amp:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    print(f"[BENCH] Rollout inference (B={i_bsz}, amp={use_amp}): {(50 * i_bsz) / dt:,.0f} steps/sec")
    print("[PASS] Milestone 4 verified.")


if __name__ == "__main__":
    main()