from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

from aw_rl import ModelConfig, TrainConfig, Trainer


def main() -> None:
    tmp_dir = Path("runs/_test_m5")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    # Tiny model & rollout for ~30-60s local smoke verification
    mcfg = ModelConfig(channels=64, num_res_blocks=2, attn_heads=4, cond_dim=64)
    tcfg = TrainConfig(
        map_stage=1,
        co_mode="all_28",      # Exercise full 28-CO tier sampler + FiLM end-to-end
        days_limit=20,
        num_envs=16,
        num_threads=4,
        steps_per_env=64,
        total_updates=3,
        ppo_epochs=2,
        minibatch_size=128,
        league_save_every=2,
        pfsp_refresh_updates=2,
        eval_every=3,
        eval_games=4,
        save_dir=str(tmp_dir),
        seed=7,
    )

    print("=== Part 1: Initial 3 PPO updates + League snapshot + Eval ===")
    trainer = Trainer(tcfg, mcfg)
    stats1 = trainer.train()
    assert trainer.update_idx == 3
    assert len(trainer.league) >= 1
    assert (tmp_dir / "latest.pt").exists()
    assert (tmp_dir / "best.pt").exists()
    assert (tmp_dir / "replays" / "eval_upd_000003.html").exists()
    for k in ("pg_loss", "v_loss", "entropy", "approx_kl"):
        assert np.isfinite(stats1[k]), f"Non-finite {k}: {stats1[k]}"

    saved_steps = trainer.global_steps
    saved_w = trainer.model.stem[0].weight.detach().clone()

    print("=== Part 2: Fresh Trainer resume from latest.pt (with active PFSP opponent) ===")
    tcfg2 = TrainConfig(**tcfg.to_dict())
    tcfg2.total_updates = 6
    tcfg2.eval_every = 6
    trainer2 = Trainer(tcfg2, mcfg)
    trainer2.load_checkpoint(tmp_dir / "latest.pt")

    assert trainer2.update_idx == 3
    assert trainer2.global_steps == saved_steps
    assert len(trainer2.league) >= 1
    assert len(trainer2.active_pfsp_nets) >= 1, "Active PFSP opponent should load on resume"
    assert torch.allclose(trainer2.model.stem[0].weight, saved_w)

    stats2 = trainer2.train()
    assert trainer2.update_idx == 6
    assert trainer2.global_steps > saved_steps
    for k in ("pg_loss", "v_loss", "entropy", "approx_kl"):
        assert np.isfinite(stats2[k]), f"Non-finite {k} after resume: {stats2[k]}"

    shutil.rmtree(tmp_dir)
    print("[PASS] Milestone 5: Masked PPO, cross-turn GAE, PFSP league, eval & resume verified.")


if __name__ == "__main__":
    main()