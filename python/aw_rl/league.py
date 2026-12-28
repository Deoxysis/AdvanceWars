from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import aw_sim
from .model import AdvanceWarsNet, ModelConfig


class COSampler:
    """Curriculum CO matchup sampler.
    Modes:
      - 'andy':   Andy vs Andy (Stage 1 tactics bootcamp)
      - 'core':   Balanced 6-CO starter set (Andy, Max, Sami, Olaf, Eagle, Drake)
      - 'all_28': All 28 COs, 80% same AWBW competitive tier + 20% cross-tier
    """

    CORE_COS = [0, 1, 2, 7, 11, 12]

    def __init__(self, mode: str = "andy", same_tier_prob: float = 0.80):
        self.mode = mode
        self.same_tier_prob = same_tier_prob
        self.tier_buckets: Dict[int, List[int]] = {}
        for cid in range(aw_sim.NUM_COS):
            t = aw_sim.co_tier(cid)
            self.tier_buckets.setdefault(t, []).append(cid)
        self.tiers = sorted(self.tier_buckets.keys())

    def sample(self, rng: np.random.Generator) -> Tuple[int, int]:
        if self.mode == "andy":
            return 0, 0
        if self.mode == "core":
            c0 = int(rng.choice(self.CORE_COS))
            c1 = int(rng.choice(self.CORE_COS))
            return c0, c1
        # 'all_28'
        if float(rng.random()) < self.same_tier_prob:
            tier = int(rng.choice(self.tiers))
            bucket = self.tier_buckets[tier]
            c0 = int(rng.choice(bucket))
            c1 = int(rng.choice(bucket))
            return c0, c1
        return int(rng.integers(0, aw_sim.NUM_COS)), int(rng.integers(0, aw_sim.NUM_COS))


@dataclass
class LeagueEntry:
    name: str
    path: str
    update_idx: int
    win_rate: float = 0.5
    games: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LeagueEntry":
        return cls(**d)


class PFSPLeague:
    """Rolling Prioritized Fictitious Self-Play opponent pool."""

    def __init__(self, league_dir: str | Path, max_pool_size: int = 30, ema_alpha: float = 0.05):
        self.league_dir = Path(league_dir)
        self.league_dir.mkdir(parents=True, exist_ok=True)
        self.max_pool_size = max_pool_size
        self.ema_alpha = ema_alpha
        self.entries: List[LeagueEntry] = []

    def __len__(self) -> int:
        return len(self.entries)

    def add_checkpoint(self, model: AdvanceWarsNet, update_idx: int) -> LeagueEntry:
        name = f"ckpt_{update_idx:06d}.pt"
        path = self.league_dir / name
        tmp = self.league_dir / f"{name}.tmp"
        payload = {
            "model_cfg": model.cfg.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "update_idx": update_idx,
        }
        torch.save(payload, tmp)
        tmp.replace(path)

        entry = LeagueEntry(name=name, path=str(path), update_idx=update_idx, win_rate=0.5, games=0)
        self.entries.append(entry)

        # Keep pool bounded while preserving the very first anchor + newest checkpoints
        while len(self.entries) > self.max_pool_size:
            # Drop the easiest mid-history entry (highest learner win rate) rather than the oldest anchor
            candidates = self.entries[1:-5] if len(self.entries) > 6 else self.entries[:-1]
            victim = max(candidates, key=lambda e: e.win_rate)
            self.entries.remove(victim)
            vp = Path(victim.path)
            if vp.exists():
                vp.unlink(missing_ok=True)
        return entry

    def record_outcome(self, entry_name: str, learner_score: float) -> None:
        """learner_score: 1.0 = win, 0.5 = draw, 0.0 = loss."""
        for e in self.entries:
            if e.name == entry_name:
                e.games += 1
                alpha = max(self.ema_alpha, 1.0 / e.games)
                e.win_rate = (1.0 - alpha) * e.win_rate + alpha * learner_score
                return

    def sample_entries(self, k: int, rng: np.random.Generator) -> List[LeagueEntry]:
        if not self.entries:
            return []
        # PFSP priority: focus heavily on checkpoints where learner win rate < 65%
        weights = np.array([(1.0 - e.win_rate) ** 2 + 0.15 for e in self.entries], dtype=np.float64)
        probs = weights / weights.sum()
        k_eff = min(k, len(self.entries))
        chosen = rng.choice(len(self.entries), size=k_eff, replace=False, p=probs)
        return [self.entries[int(i)] for i in chosen]

    def load_model(self, entry: LeagueEntry, device: torch.device) -> AdvanceWarsNet:
        ckpt = torch.load(entry.path, map_location=device, weights_only=False)
        net = AdvanceWarsNet(ModelConfig.from_dict(ckpt["model_cfg"])).to(device)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net

    def state_dict(self) -> List[dict]:
        return [e.to_dict() for e in self.entries]

    def load_state_dict(self, data: List[dict]) -> None:
        loaded: List[LeagueEntry] = []
        for d in data:
            entry = LeagueEntry.from_dict(d)
            # Re-anchor path inside current league_dir (essential when moving Kaggle input -> working)
            local_path = self.league_dir / entry.name
            if local_path.exists():
                entry.path = str(local_path)
                loaded.append(entry)
            elif Path(entry.path).exists():
                loaded.append(entry)
        self.entries = loaded