from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import aw_sim
from .greedy_bot import GreedyBot
from .league import COSampler, LeagueEntry, PFSPLeague
from .maps import MapSpec, get_curriculum_maps
from .model import (
    ACTION_DIM,
    GLOBAL_FEAT_DIM,
    MAX_MAP_H,
    MAX_MAP_W,
    OBS_CHANNELS,
    AdvanceWarsNet,
    ModelConfig,
)
from .viewer import ReplayRecorder, save_html_replay


@dataclass
class TrainConfig:
    # Curriculum & ruleset
    map_stage: int = 1             # 1=micro, 2=ground/air, 3=full 7-map pool
    co_mode: str = "andy"          # 'andy' | 'core' | 'all_28'
    days_limit: int = 35
    capture_limit: int = 0
    include_rot180: bool = True

    # Environment & rollout sizing
    num_envs: int = 64
    num_threads: int = 4
    steps_per_env: int = 256       # Total env steps per update = num_envs * steps_per_env
    self_frac: float = 0.50        # Latest vs latest (both players learn)
    pfsp_frac: float = 0.375       # Latest vs active PFSP checkpoints
    greedy_frac: float = 0.125     # Latest vs GreedyBot sparring
    active_pfsp_models: int = 2    # Number of frozen PFSP nets held on GPU simultaneously
    pfsp_refresh_updates: int = 5  # Re-sample active PFSP checkpoints every N updates

    # PPO hyperparameters
    total_updates: int = 500
    lr: float = 3e-4
    min_lr: float = 5e-5
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_end: float = 0.005
    max_grad_norm: float = 0.5
    ppo_epochs: int = 3
    minibatch_size: int = 256
    target_kl: float = 0.03
    use_amp: bool = True

    # Zero-sum dense shaping annealing (alpha_start -> alpha_end over total_updates)
    shaping_alpha_start: float = 1.0
    shaping_alpha_end: float = 0.0
    base_w_income: float = 0.05
    base_w_army: float = 0.005
    base_w_cap: float = 0.02
    draw_reward: float = -0.1

    # League, evaluation & Kaggle persistence
    save_dir: str = "runs/aw_ppo"
    league_save_every: int = 15    # Add frozen snapshot to PFSP pool every N updates
    eval_every: int = 20           # Canary eval vs GreedyBot every N updates
    eval_games: int = 12
    checkpoint_every_min: float = 25.0
    max_wall_minutes: float = 0.0  # >0 for Kaggle auto-stop (e.g. 660 for 11h)
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RolloutBuffer:
    """Compact CPU rollout storage (float16 obs) with per-(env, player) GAE streams."""

    def __init__(self, capacity: int, num_envs: int):
        self.capacity = capacity
        self.num_envs = num_envs
        self.obs = np.zeros((capacity, OBS_CHANNELS, MAX_MAP_H, MAX_MAP_W), dtype=np.float16)
        self.gfeat = np.zeros((capacity, GLOBAL_FEAT_DIM), dtype=np.float32)
        self.co_ids = np.zeros((capacity, 2), dtype=np.int32)
        self.phase = np.zeros((capacity,), dtype=np.int32)
        self.mask = np.zeros((capacity, ACTION_DIM), dtype=np.uint8)
        self.actions = np.zeros((capacity,), dtype=np.int32)
        self.log_probs = np.zeros((capacity,), dtype=np.float32)
        self.values = np.zeros((capacity,), dtype=np.float32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.uint8)
        self.advantages = np.zeros((capacity,), dtype=np.float32)
        self.returns = np.zeros((capacity,), dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.size = 0
        self.last_idx = [[-1, -1] for _ in range(self.num_envs)]
        self.streams: List[List[List[int]]] = [[[], []] for _ in range(self.num_envs)]

    def add(
        self,
        env_i: int,
        player: int,
        obs: np.ndarray,
        gfeat: np.ndarray,
        co_ids: np.ndarray,
        phase: int,
        mask: np.ndarray,
        action: int,
        log_prob: float,
        value: float,
    ) -> int:
        idx = self.size
        self.obs[idx] = obs.astype(np.float16, copy=False)
        self.gfeat[idx] = gfeat
        self.co_ids[idx] = co_ids
        self.phase[idx] = phase
        self.mask[idx] = mask
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.values[idx] = value
        self.rewards[idx] = 0.0
        self.dones[idx] = 0

        self.last_idx[env_i][player] = idx
        self.streams[env_i][player].append(idx)
        self.size += 1
        return idx

    def credit_step(
        self,
        env_i: int,
        r_p0: float,
        done: bool,
        winner: int,
        draw_reward: float,
    ) -> None:
        if done and winner == aw_sim.OWNER_NEUTRAL:
            r0 = draw_reward
            r1 = draw_reward
        else:
            r0 = r_p0
            r1 = -r_p0

        idx0 = self.last_idx[env_i][0]
        if idx0 != -1:
            self.rewards[idx0] += r0
            if done:
                self.dones[idx0] = 1

        idx1 = self.last_idx[env_i][1]
        if idx1 != -1:
            self.rewards[idx1] += r1
            if done:
                self.dones[idx1] = 1

    def clear_env_cursors(self, env_i: int) -> None:
        self.last_idx[env_i][0] = -1
        self.last_idx[env_i][1] = -1

    def compute_gae(
        self,
        v_boot: np.ndarray,
        cur_player: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        for i in range(self.num_envs):
            for p in (0, 1):
                stream = self.streams[i][p]
                if not stream:
                    continue
                last = stream[-1]
                if self.dones[last]:
                    next_val = 0.0
                else:
                    # Zero-sum symmetry: V(s_for_p) = -V(s_for_opp) if rollout cut mid-opponent-turn
                    next_val = float(v_boot[i]) if int(cur_player[i]) == p else -float(v_boot[i])
                gae = 0.0
                for idx in reversed(stream):
                    non_term = 0.0 if self.dones[idx] else 1.0
                    delta = self.rewards[idx] + gamma * next_val * non_term - self.values[idx]
                    gae = delta + gamma * gae_lambda * non_term * gae
                    self.advantages[idx] = gae
                    self.returns[idx] = gae + self.values[idx]
                    next_val = float(self.values[idx])


def evaluate_vs_greedy(
    model: AdvanceWarsNet,
    maps: List[MapSpec],
    co_sampler: COSampler,
    device: torch.device,
    games: int = 10,
    days_limit: int = 35,
    capture_limit: int = 0,
    seed: int = 12345,
    replay_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Deterministic canary evaluation of current policy vs GreedyBot."""
    model.eval()
    rng = np.random.default_rng(seed)
    greedy = GreedyBot(seed=seed + 77)
    wins = 0
    draws = 0
    total_days = 0

    for g in range(games):
        spec = maps[g % len(maps)]
        co0, co1 = co_sampler.sample(rng)
        # Mirror COs in eval so win rate measures skill, not CO matchup bias
        co1 = co0
        learner_side = g % 2

        env = aw_sim.AdvanceWarsEnv()
        cfg = aw_sim.EnvConfig()
        cfg.days_limit = days_limit
        cfg.capture_limit = capture_limit
        env.reset(spec.to_cpp(), co0, co1, cfg)

        rec = ReplayRecorder(spec.height, spec.width, co0, co1) if (g == 0 and replay_path is not None) else None
        if rec:
            rec.record(env, f"Eval start (Learner=P{learner_side}, Greedy=P{1 - learner_side})")

        steps = 0
        with torch.no_grad():
            while not env.game_over and steps < 5000:
                obs, gfeat, co_ids, phase, mask = env.observe()
                cur = env.current_player
                if cur == learner_side:
                    t_obs = torch.from_numpy(obs).unsqueeze(0).to(device)
                    t_gf = torch.from_numpy(gfeat).unsqueeze(0).to(device)
                    t_co = torch.from_numpy(co_ids).unsqueeze(0).long().to(device)
                    t_ph = torch.tensor([phase], dtype=torch.long, device=device)
                    t_mk = torch.from_numpy(mask).unsqueeze(0).to(device)
                    act_t, _, _, _ = model.get_action_and_value(
                        t_obs, t_gf, t_co, t_ph, t_mk, deterministic=True
                    )
                    action = int(act_t.item())
                else:
                    action = greedy.act(obs, gfeat, co_ids, phase, mask)

                prev_p, prev_d = cur, env.day
                env.step(action)
                steps += 1
                if rec and (env.game_over or env.current_player != prev_p or env.day != prev_d):
                    rec.record(env, f"End of P{prev_p} Day {prev_d}")

        if env.winner == learner_side:
            wins += 1
        elif env.winner == aw_sim.OWNER_NEUTRAL:
            draws += 1
        total_days += env.day
        if rec and replay_path is not None:
            replay_path.parent.mkdir(parents=True, exist_ok=True)
            save_html_replay(rec.frames, replay_path)

    model.train()
    return {
        "greedy_wr": wins / max(1, games),
        "greedy_draw": draws / max(1, games),
        "greedy_avg_days": total_days / max(1, games),
    }


class Trainer:
    def __init__(
        self,
        train_cfg: TrainConfig,
        model_cfg: Optional[ModelConfig] = None,
        device: Optional[torch.device] = None,
    ):
        self.cfg = train_cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.cfg.use_amp and (self.device.type == "cuda")

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        self.rng = np.random.default_rng(self.cfg.seed)

        self.save_dir = Path(self.cfg.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.replay_dir = self.save_dir / "replays"
        self.metrics_path = self.save_dir / "metrics.jsonl"

        self.model = AdvanceWarsNet(model_cfg or ModelConfig()).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, eps=1e-5, weight_decay=1e-4)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.league = PFSPLeague(self.save_dir / "league", max_pool_size=30)
        self.co_sampler = COSampler(mode=self.cfg.co_mode)
        self.greedy = GreedyBot(seed=self.cfg.seed + 999)

        self.maps = get_curriculum_maps(max_stage=self.cfg.map_stage, include_rot180=self.cfg.include_rot180)
        self.cpp_maps = [m.to_cpp() for m in self.maps]

        self.vec = aw_sim.VecEnv(self.cfg.num_envs, self.cfg.num_threads)
        self.buf = RolloutBuffer(self.cfg.num_envs * self.cfg.steps_per_env, self.cfg.num_envs)

        # Slot assignments per env: 'self', 'pfsp', or 'greedy'
        self.env_kind: List[str] = ["self"] * self.cfg.num_envs
        self.env_learner_side = np.zeros(self.cfg.num_envs, dtype=np.int32)
        self.env_pfsp_slot = np.full(self.cfg.num_envs, -1, dtype=np.int32)
        self.active_pfsp_entries: List[LeagueEntry] = []
        self.active_pfsp_nets: List[AdvanceWarsNet] = []

        self.update_idx = 0
        self.global_steps = 0
        self.elapsed_train_secs = 0.0
        self.best_greedy_wr = -1.0

        self._assign_env_slots()
        for i in range(self.cfg.num_envs):
            self._reset_single_env(i)

    def _current_shaping_alpha(self) -> float:
        frac = min(1.0, self.update_idx / max(1, self.cfg.total_updates))
        return self.cfg.shaping_alpha_start + frac * (self.cfg.shaping_alpha_end - self.cfg.shaping_alpha_start)

    def _current_lr_and_ent(self) -> Tuple[float, float]:
        frac = min(1.0, self.update_idx / max(1, self.cfg.total_updates))
        lr = self.cfg.lr + frac * (self.cfg.min_lr - self.cfg.lr)
        ent = self.cfg.ent_coef + frac * (self.cfg.ent_coef_end - self.cfg.ent_coef)
        return lr, ent

    def _make_env_cfg(self) -> aw_sim.EnvConfig:
        alpha = self._current_shaping_alpha()
        ec = aw_sim.EnvConfig()
        ec.days_limit = self.cfg.days_limit
        ec.capture_limit = self.cfg.capture_limit
        ec.w_income = self.cfg.base_w_income * alpha
        ec.w_army = self.cfg.base_w_army * alpha
        ec.w_cap = self.cfg.base_w_cap * alpha
        ec.draw_reward = self.cfg.draw_reward
        return ec

    def _assign_env_slots(self) -> None:
        n = self.cfg.num_envs
        n_greedy = int(round(n * self.cfg.greedy_frac))
        n_pfsp = int(round(n * self.cfg.pfsp_frac)) if len(self.league) > 0 else 0
        n_self = max(1, n - n_greedy - n_pfsp)
        # Re-normalize in case n is tiny
        while n_self + n_pfsp + n_greedy > n:
            if n_pfsp > 0:
                n_pfsp -= 1
            elif n_greedy > 0:
                n_greedy -= 1
            else:
                n_self -= 1

        idx = 0
        for _ in range(n_self):
            self.env_kind[idx] = "self"
            self.env_pfsp_slot[idx] = -1
            idx += 1
        k_pfsp = max(1, len(self.active_pfsp_nets))
        for j in range(n_pfsp):
            self.env_kind[idx] = "pfsp"
            self.env_pfsp_slot[idx] = j % k_pfsp
            idx += 1
        while idx < n:
            self.env_kind[idx] = "greedy"
            self.env_pfsp_slot[idx] = -1
            idx += 1

    def _refresh_active_pfsp(self) -> None:
        if len(self.league) == 0:
            self.active_pfsp_entries = []
            self.active_pfsp_nets = []
            self._assign_env_slots()
            return
        self.active_pfsp_entries = self.league.sample_entries(self.cfg.active_pfsp_models, self.rng)
        self.active_pfsp_nets = [self.league.load_model(e, self.device) for e in self.active_pfsp_entries]
        self._assign_env_slots()

    def _reset_single_env(self, i: int) -> None:
        m_idx = int(self.rng.integers(0, len(self.cpp_maps)))
        co0, co1 = self.co_sampler.sample(self.rng)
        self.env_learner_side[i] = int(self.rng.integers(0, 2))
        self.vec.reset_env(i, self.cpp_maps[m_idx], co0, co1, self._make_env_cfg())
        self.buf.clear_env_cursors(i)

    def collect_rollout(self) -> Dict[str, float]:
        self.model.eval()
        self.buf.reset()
        n = self.cfg.num_envs
        ep_finished = 0
        greedy_wins = 0
        greedy_games = 0
        pfsp_wins = 0
        pfsp_games = 0

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(self.cfg.steps_per_env):
                obs, gfeat, co_ids, phases, masks, cur_p = self.vec.observe_batch()
                actions = np.zeros(n, dtype=np.int32)

                # Partition envs by which policy acts on this micro-step
                learner_idx: List[int] = []
                pfsp_groups: Dict[int, List[int]] = {}
                greedy_idx: List[int] = []

                for i in range(n):
                    kind = self.env_kind[i]
                    if kind == "self" or int(cur_p[i]) == int(self.env_learner_side[i]):
                        learner_idx.append(i)
                    elif kind == "pfsp" and self.env_pfsp_slot[i] >= 0 and self.env_pfsp_slot[i] < len(self.active_pfsp_nets):
                        pfsp_groups.setdefault(int(self.env_pfsp_slot[i]), []).append(i)
                    else:
                        greedy_idx.append(i)

                # 1. Main learner batched forward pass
                if learner_idx:
                    li = np.asarray(learner_idx, dtype=np.int64)
                    t_obs = torch.from_numpy(obs[li]).to(self.device, non_blocking=True)
                    t_gf = torch.from_numpy(gfeat[li]).to(self.device, non_blocking=True)
                    t_co = torch.from_numpy(co_ids[li]).to(self.device, dtype=torch.long, non_blocking=True)
                    t_ph = torch.from_numpy(phases[li]).to(self.device, dtype=torch.long, non_blocking=True)
                    t_mk = torch.from_numpy(masks[li]).to(self.device, non_blocking=True)

                    with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                        act_t, lp_t, _, val_t = self.model.get_action_and_value(t_obs, t_gf, t_co, t_ph, t_mk)

                    act_np = act_t.cpu().numpy()
                    lp_np = lp_t.cpu().numpy()
                    val_np = val_t.cpu().numpy()
                    for k, env_i in enumerate(learner_idx):
                        a = int(act_np[k])
                        actions[env_i] = a
                        self.buf.add(
                            env_i, int(cur_p[env_i]),
                            obs[env_i], gfeat[env_i], co_ids[env_i], int(phases[env_i]), masks[env_i],
                            a, float(lp_np[k]), float(val_np[k]),
                        )

                # 2. Frozen PFSP opponent batched forward passes
                for slot, idxs in pfsp_groups.items():
                    pi = np.asarray(idxs, dtype=np.int64)
                    net = self.active_pfsp_nets[slot]
                    t_obs = torch.from_numpy(obs[pi]).to(self.device, non_blocking=True)
                    t_gf = torch.from_numpy(gfeat[pi]).to(self.device, non_blocking=True)
                    t_co = torch.from_numpy(co_ids[pi]).to(self.device, dtype=torch.long, non_blocking=True)
                    t_ph = torch.from_numpy(phases[pi]).to(self.device, dtype=torch.long, non_blocking=True)
                    t_mk = torch.from_numpy(masks[pi]).to(self.device, non_blocking=True)
                    with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                        act_t, _, _, _ = net.get_action_and_value(t_obs, t_gf, t_co, t_ph, t_mk)
                    act_np = act_t.cpu().numpy()
                    for k, env_i in enumerate(idxs):
                        actions[env_i] = int(act_np[k])

                # 3. GreedyBot CPU heuristic slots
                for env_i in greedy_idx:
                    actions[env_i] = self.greedy.act(
                        obs[env_i], gfeat[env_i], co_ids[env_i], int(phases[env_i]), masks[env_i]
                    )

                # Step all environments in C++ OpenMP batch
                r_p0, _, dones, _, winners, _ = self.vec.step_batch(actions)
                self.global_steps += n

                for i in range(n):
                    done = bool(dones[i])
                    self.buf.credit_step(i, float(r_p0[i]), done, int(winners[i]), self.cfg.draw_reward)
                    if done:
                        ep_finished += 1
                        kind = self.env_kind[i]
                        w = int(winners[i])
                        ls = int(self.env_learner_side[i])
                        score = 0.5 if w == aw_sim.OWNER_NEUTRAL else (1.0 if w == ls else 0.0)
                        if kind == "greedy":
                            greedy_games += 1
                            if w == ls:
                                greedy_wins += 1
                        elif kind == "pfsp" and 0 <= self.env_pfsp_slot[i] < len(self.active_pfsp_entries):
                            pfsp_games += 1
                            if w == ls:
                                pfsp_wins += 1
                            self.league.record_outcome(self.active_pfsp_entries[self.env_pfsp_slot[i]].name, score)
                        self._reset_single_env(i)

            # Bootstrap values from final observations
            obs_e, gf_e, co_e, ph_e, _, cur_e = self.vec.observe_batch()
            t_obs = torch.from_numpy(obs_e).to(self.device)
            t_gf = torch.from_numpy(gf_e).to(self.device)
            t_co = torch.from_numpy(co_e).to(self.device, dtype=torch.long)
            t_ph = torch.from_numpy(ph_e).to(self.device, dtype=torch.long)
            with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                _, v_boot_t = self.model(t_obs, t_gf, t_co, t_ph)
            v_boot = v_boot_t.float().cpu().numpy()

        self.buf.compute_gae(v_boot, cur_e, self.cfg.gamma, self.cfg.gae_lambda)
        dt = time.perf_counter() - t0
        return {
            "rollout_sec": dt,
            "rollout_sps": (n * self.cfg.steps_per_env) / max(1e-6, dt),
            "transitions": float(self.buf.size),
            "ep_finished": float(ep_finished),
            "train_greedy_wr": (greedy_wins / greedy_games) if greedy_games > 0 else float("nan"),
            "train_pfsp_wr": (pfsp_wins / pfsp_games) if pfsp_games > 0 else float("nan"),
        }

    def ppo_update(self) -> Dict[str, float]:
        self.model.train()
        lr, ent_coef = self._current_lr_and_ent()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

        n = self.buf.size
        if n == 0:
            return {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0, "explained_var": 0.0}

        adv = self.buf.advantages[:n]
        ret = self.buf.returns[:n]
        val_old = self.buf.values[:n]

        # Explained variance of critic before update
        var_y = float(np.var(ret))
        explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(ret - val_old) / var_y)

        # Normalize advantages across the rollout
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        pg_losses, v_losses, entropies, kls, clipfracs = [], [], [], [], []
        t0 = time.perf_counter()
        early_stop = False

        for _ in range(self.cfg.ppo_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, self.cfg.minibatch_size):
                mb = perm[start : start + self.cfg.minibatch_size]
                if len(mb) < 8:
                    continue

                b_obs = torch.from_numpy(self.buf.obs[mb]).to(self.device, dtype=torch.float32, non_blocking=True)
                b_gf = torch.from_numpy(self.buf.gfeat[mb]).to(self.device, non_blocking=True)
                b_co = torch.from_numpy(self.buf.co_ids[mb]).to(self.device, dtype=torch.long, non_blocking=True)
                b_ph = torch.from_numpy(self.buf.phase[mb]).to(self.device, dtype=torch.long, non_blocking=True)
                b_mk = torch.from_numpy(self.buf.mask[mb]).to(self.device, non_blocking=True)
                b_act = torch.from_numpy(self.buf.actions[mb]).to(self.device, dtype=torch.long, non_blocking=True)
                b_old_lp = torch.from_numpy(self.buf.log_probs[mb]).to(self.device, non_blocking=True)
                b_adv = torch.from_numpy(adv_norm[mb]).to(self.device, non_blocking=True)
                b_ret = torch.from_numpy(ret[mb]).to(self.device, non_blocking=True)
                b_old_v = torch.from_numpy(val_old[mb]).to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    _, new_lp, entropy, new_val = self.model.get_action_and_value(
                        b_obs, b_gf, b_co, b_ph, b_mk, action=b_act
                    )

                log_ratio = new_lp - b_old_lp
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clipfrac = ((ratio - 1.0).abs() > self.cfg.clip_coef).float().mean().item()

                pg_loss1 = -b_adv * ratio
                pg_loss2 = -b_adv * torch.clamp(ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Clipped value loss prevents critic blowup on sparse terminal rewards
                v_clipped = b_old_v + torch.clamp(new_val - b_old_v, -self.cfg.clip_coef, self.cfg.clip_coef)
                v_loss = 0.5 * torch.max((new_val - b_ret) ** 2, (v_clipped - b_ret) ** 2).mean()

                ent_loss = entropy.mean()
                loss = pg_loss + self.cfg.vf_coef * v_loss - ent_coef * ent_loss

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropies.append(ent_loss.item())
                kls.append(approx_kl)
                clipfracs.append(clipfrac)

                if self.cfg.target_kl > 0 and approx_kl > 1.5 * self.cfg.target_kl:
                    early_stop = True
                    break
            if early_stop:
                break

        return {
            "update_sec": time.perf_counter() - t0,
            "lr": lr,
            "shaping_alpha": self._current_shaping_alpha(),
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
            "explained_var": explained_var,
        }

    def save_checkpoint(self, filename: str = "latest.pt") -> Path:
        path = self.save_dir / filename
        tmp = self.save_dir / f"{filename}.tmp"
        payload = {
            "model_cfg": self.model.cfg.to_dict(),
            "train_cfg": self.cfg.to_dict(),
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "update_idx": self.update_idx,
            "global_steps": self.global_steps,
            "elapsed_train_secs": self.elapsed_train_secs,
            "best_greedy_wr": self.best_greedy_wr,
            "league_meta": self.league.state_dict(),
        }
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    def load_checkpoint(
        self,
        ckpt_path: str | Path,
        weights_only_transfer: bool = False,
        copy_league_from: Optional[str | Path] = None,
    ) -> None:
        """Resume a run cleanly (or transfer weights into a new curriculum stage)."""
        ckpt_path = Path(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        # Copy league checkpoints into current save_dir if resuming from read-only Kaggle /kaggle/input
        src_league = Path(copy_league_from) if copy_league_from else (ckpt_path.parent / "league")
        if src_league.exists() and src_league.resolve() != self.league.league_dir.resolve():
            for f in src_league.glob("*.pt"):
                dst = self.league.league_dir / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)

        self.model.load_state_dict(ckpt["model_state"])
        if not weights_only_transfer:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scaler_state" in ckpt and self.use_amp:
                self.scaler.load_state_dict(ckpt["scaler_state"])
            self.update_idx = int(ckpt["update_idx"])
            self.global_steps = int(ckpt["global_steps"])
            self.elapsed_train_secs = float(ckpt.get("elapsed_train_secs", 0.0))
            self.best_greedy_wr = float(ckpt.get("best_greedy_wr", -1.0))

        if "league_meta" in ckpt:
            self.league.load_state_dict(ckpt["league_meta"])
            self._refresh_active_pfsp()

    def train(self) -> Dict[str, float]:
        session_start = time.monotonic()
        last_ckpt_time = session_start
        last_log: Dict[str, float] = {}

        while self.update_idx < self.cfg.total_updates:
            upd_t0 = time.monotonic()

            if self.update_idx > 0 and self.update_idx % self.cfg.pfsp_refresh_updates == 0:
                self._refresh_active_pfsp()

            r_stats = self.collect_rollout()
            u_stats = self.ppo_update()
            self.update_idx += 1
            self.elapsed_train_secs += time.monotonic() - upd_t0

            log_row: Dict[str, float] = {
                "update": float(self.update_idx),
                "global_steps": float(self.global_steps),
                "league_size": float(len(self.league)),
                **r_stats,
                **u_stats,
            }

            # Add frozen snapshot to PFSP league
            if self.update_idx % self.cfg.league_save_every == 0:
                self.league.add_checkpoint(self.model, self.update_idx)
                if len(self.active_pfsp_nets) == 0:
                    self._refresh_active_pfsp()

            # Canary eval vs GreedyBot
            if self.update_idx % self.cfg.eval_every == 0 or self.update_idx == self.cfg.total_updates:
                eval_maps = get_curriculum_maps(max_stage=self.cfg.map_stage, include_rot180=False)
                rpath = self.replay_dir / f"eval_upd_{self.update_idx:06d}.html"
                e_stats = evaluate_vs_greedy(
                    self.model,
                    eval_maps,
                    self.co_sampler,
                    self.device,
                    games=self.cfg.eval_games,
                    days_limit=self.cfg.days_limit,
                    capture_limit=self.cfg.capture_limit,
                    seed=self.cfg.seed + self.update_idx,
                    replay_path=rpath,
                )
                log_row.update(e_stats)
                if e_stats["greedy_wr"] >= self.best_greedy_wr:
                    self.best_greedy_wr = e_stats["greedy_wr"]
                    self.save_checkpoint("best.pt")

            # Log JSONL & concise stdout line
            clean_row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in log_row.items()}
            with self.metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(clean_row) + "\n")

            eval_txt = (
                f" | EvalGreedy={log_row['greedy_wr']*100:.1f}% (avgDay={log_row['greedy_avg_days']:.1f})"
                if "greedy_wr" in log_row
                else ""
            )
            print(
                f"[Upd {self.update_idx:4d}/{self.cfg.total_updates}] "
                f"steps={self.global_steps:,} | sps={r_stats['rollout_sps']:,.0f} | "
                f"pg={u_stats['pg_loss']:+.4f} vf={u_stats['v_loss']:.4f} "
                f"ent={u_stats['entropy']:.3f} kl={u_stats['approx_kl']:.4f} "
                f"ev={u_stats['explained_var']:.3f} alpha={u_stats['shaping_alpha']:.2f} "
                f"pool={len(self.league)}{eval_txt}",
                flush=True,
            )
            last_log = log_row

            now = time.monotonic()
            if (now - last_ckpt_time) >= self.cfg.checkpoint_every_min * 60.0:
                self.save_checkpoint("latest.pt")
                last_ckpt_time = now

            if self.cfg.max_wall_minutes > 0 and (now - session_start) >= self.cfg.max_wall_minutes * 60.0:
                print(f"[INFO] Hit max_wall_minutes={self.cfg.max_wall_minutes}; saving & exiting cleanly.", flush=True)
                self.save_checkpoint("latest.pt")
                return last_log

        self.save_checkpoint("latest.pt")
        return last_log