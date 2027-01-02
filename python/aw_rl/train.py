from __future__ import annotations

import datetime
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

import aw_sim
from .greedy_bot import GreedyBot
from .league import COSampler, LeagueEntry, PFSPLeague
from .maps import MapSpec, get_curriculum_maps, get_eval_maps
from .model import (
    GLOBAL_FEAT_DIM,
    NON_SPATIAL_DIM,
    OBS_CHANNELS,
    AdvanceWarsNet,
    ModelConfig,
)
from .viewer import ReplayRecorder, save_html_replay


def get_dist_info() -> Tuple[int, int, int]:
    """Return (rank, local_rank, world_size) from torchrun env vars or active process group."""
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        return rank, local_rank, world_size
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, local_rank, world_size


def init_distributed(timeout_minutes: int = 30) -> Tuple[int, int, int]:
    """Initialize NCCL/Gloo process group when launched under torchrun (WORLD_SIZE > 1)."""
    rank, local_rank, world_size = get_dist_info()
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend=backend,
            timeout=datetime.timedelta(minutes=timeout_minutes),
        )
        rank, local_rank, world_size = get_dist_info()
    return rank, local_rank, world_size


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


class _DDPActionValueWrapper(nn.Module):
    """Routes get_action_and_value through forward() so DDP backward hooks fire properly."""

    def __init__(self, net: AdvanceWarsNet):
        super().__init__()
        self.net = net

    def forward(
        self,
        obs: torch.Tensor,
        gfeat: torch.Tensor,
        co_ids: torch.Tensor,
        phase: torch.Tensor,
        mask: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ):
        return self.net.get_action_and_value(
            obs, gfeat, co_ids, phase, mask, action=action, deterministic=deterministic
        )


@dataclass
class TrainConfig:
    # Curriculum & ruleset
    map_stage: int = 1             # 1=micro, 2=ground/air, 3=full map pool + AWBW Live League
    co_mode: str = "andy"          # 'andy' | 'core' | 'all_28'
    days_limit: int = 35
    capture_limit: int = 0
    include_rot180: bool = True
    randomize_rules: bool = True   # Domain-randomize match settings in Stage >= 2 (70% standard / 30% challenger)
    variant_rules_prob: float = 0.30

    # Environment & rollout sizing (per rank in DDP)
    num_envs: int = 64
    num_threads: int = 4
    steps_per_env: int = 256       # Per-rank env steps per update = num_envs * steps_per_env
    self_frac: float = 0.50        # Latest vs latest (both players learn)
    pfsp_frac: float = 0.25        # Latest vs active PFSP checkpoints
    greedy_frac: float = 0.25      # Latest vs GreedyBot sparring
    active_pfsp_models: int = 2    # Number of frozen PFSP nets held on GPU simultaneously
    pfsp_refresh_updates: int = 5  # Re-sample active PFSP checkpoints every N updates

    # PPO hyperparameters
    total_updates: int = 800
    lr: float = 3e-4
    min_lr: float = 5e-5
    gamma: float = 0.997           # Legacy per-micro-step discount (only used if use_turn_gamma=False)
    gamma_turn: float = 0.975      # Turn-level discount applied ONLY on END_TURN (1.0 within a turn)
    use_turn_gamma: bool = True    # Prevents long-map micro-step horizon collapse
    gae_lambda: float = 0.95       # Applied on turn boundaries when use_turn_gamma=True (1.0 within a turn)
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.008
    ent_coef_end: float = 0.002
    max_grad_norm: float = 0.5
    ppo_epochs: int = 3
    minibatch_size: int = 256      # Per-rank minibatch size (effective batch = minibatch_size * world_size)
    target_kl: float = 0.03
    critic_warmup_updates: int = 0 # KL-anchored critic warmup updates (auto-enabled on --transfer)
    use_amp: bool = True
    ddp_find_unused_parameters: bool = True

    # Zero-sum wealth-neutral dense shaping annealing (alpha_start -> alpha_end over total_updates)
    shaping_alpha_start: float = 0.50
    shaping_alpha_end: float = 0.05
    base_w_income: float = 0.05
    base_w_army: float = 0.005
    base_w_cap: float = 0.02
    draw_reward: float = -0.1

    # League, evaluation & Kaggle persistence
    save_dir: str = "runs/aw_ppo"
    league_save_every: int = 20
    eval_every: int = 25
    eval_games: int = 12
    checkpoint_every_min: float = 25.0
    max_wall_minutes: float = 0.0
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RolloutBuffer:
    """Compact CPU rollout storage (float16 obs) sized to the active stage's (obs_h, obs_w) canvas."""

    def __init__(self, capacity: int, num_envs: int, obs_h: int, obs_w: int):
        self.capacity = capacity
        self.num_envs = num_envs
        self.obs_h = obs_h
        self.obs_w = obs_w
        self.obs_tiles = obs_h * obs_w
        self.action_dim = self.obs_tiles + NON_SPATIAL_DIM

        self.obs = np.zeros((capacity, OBS_CHANNELS, obs_h, obs_w), dtype=np.float16)
        self.gfeat = np.zeros((capacity, GLOBAL_FEAT_DIM), dtype=np.float32)
        self.co_ids = np.zeros((capacity, 2), dtype=np.int32)
        self.phase = np.zeros((capacity,), dtype=np.int32)
        self.mask = np.zeros((capacity, self.action_dim), dtype=np.uint8)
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
        use_turn_gamma: bool = True,
        gamma_turn: float = 0.975,
    ) -> None:
        """Compute per-(env, player) GAE.

        When use_turn_gamma=True (recommended):
          - Intra-turn micro-steps use step_gamma=1.0, step_lambda=1.0 so credit propagates
            unattenuated across arbitrary turn lengths (10 micro-steps on 8x8 or 120 on 30x25)
            and intermediate critic noise within the same turn telescopes out.
          - Turn-ending actions (phase==0 and action==obs_tiles + OFF_END_TURN) apply
            step_gamma=gamma_turn and step_lambda=gae_lambda, keeping terminal win/loss
            credit strong across 25..45+ day games.
        """
        end_turn_action = self.obs_tiles + int(getattr(aw_sim, "OFF_END_TURN", 2))
        select_actor_phase = int(getattr(aw_sim, "PHASE_SELECT_ACTOR", 0))

        for i in range(self.num_envs):
            for p in (0, 1):
                stream = self.streams[i][p]
                if not stream:
                    continue
                last = stream[-1]
                if self.dones[last]:
                    next_val = 0.0
                else:
                    next_val = float(v_boot[i]) if int(cur_player[i]) == p else -float(v_boot[i])
                gae = 0.0
                for idx in reversed(stream):
                    non_term = 0.0 if self.dones[idx] else 1.0
                    if use_turn_gamma:
                        is_turn_end = (
                            int(self.phase[idx]) == select_actor_phase
                            and int(self.actions[idx]) == end_turn_action
                        )
                        step_gamma = gamma_turn if is_turn_end else 1.0
                        step_lambda = gae_lambda if is_turn_end else 1.0
                    else:
                        step_gamma = gamma
                        step_lambda = gae_lambda
                    delta = self.rewards[idx] + step_gamma * next_val * non_term - self.values[idx]
                    gae = delta + step_gamma * step_lambda * non_term * gae
                    self.advantages[idx] = gae
                    self.returns[idx] = gae + self.values[idx]
                    next_val = float(self.values[idx])


def _compute_canvas_shape(maps: List[MapSpec]) -> Tuple[int, int]:
    """Computes tightest rectangular (obs_h, obs_w) covering all maps in the pool."""
    h = max(m.height for m in maps)
    w = max(m.width for m in maps)
    while h * w < aw_sim.NUM_UNITS:
        if h <= w and h < aw_sim.MAX_MAP_H:
            h += 1
        elif w < aw_sim.MAX_MAP_W:
            w += 1
        else:
            break
    return h, w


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
    """Deterministic canary evaluation of current policy vs GreedyBot at native map size."""
    model.eval()
    rng = np.random.default_rng(seed)
    greedy = GreedyBot(seed=seed + 77)
    wins = 0
    draws = 0
    total_days = 0

    for g in range(games):
        spec = maps[g % len(maps)]
        co0, co1 = co_sampler.sample(rng)
        co1 = co0
        learner_side = g % 2

        env = aw_sim.AdvanceWarsEnv()
        cfg = aw_sim.EnvConfig()
        cfg.days_limit = days_limit
        cfg.capture_limit = capture_limit if capture_limit > 0 else spec.capture_limit
        env.reset(spec.to_cpp(), co0, co1, cfg, fit_obs=True)

        rec = ReplayRecorder(spec.height, spec.width, co0, co1) if (g == 0 and replay_path is not None) else None
        if rec:
            rec.record(env, f"Eval start (Learner=P{learner_side}, Greedy=P{1 - learner_side})")

        steps = 0
        with torch.no_grad():
            while not env.game_over and steps < 8000:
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
        self.rank, self.local_rank, self.world_size = init_distributed()
        self.is_distributed = self.world_size > 1
        self.is_main = self.rank == 0

        if device is not None:
            self.device = device
        elif torch.cuda.is_available():
            if self.is_distributed:
                torch.cuda.set_device(self.local_rank)
                self.device = torch.device(f"cuda:{self.local_rank}")
            else:
                self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.use_amp = self.cfg.use_amp and (self.device.type == "cuda")
        if self.is_distributed:
            torch.set_num_threads(1)

        rank_seed = self.cfg.seed + 10007 * self.rank
        torch.manual_seed(rank_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(rank_seed)
        np.random.seed(rank_seed)
        self.rng = np.random.default_rng(rank_seed)

        self.save_dir = Path(self.cfg.save_dir)
        if self.is_main:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        self._barrier()

        self.replay_dir = self.save_dir / "replays"
        self.metrics_path = self.save_dir / "metrics.jsonl"

        self.model = AdvanceWarsNet(model_cfg or ModelConfig()).to(self.device)
        self._av_wrapper = _DDPActionValueWrapper(self.model)
        if self.is_distributed:
            if self.device.type == "cuda":
                self.ddp_model: nn.Module = DDP(
                    self._av_wrapper,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank,
                    find_unused_parameters=self.cfg.ddp_find_unused_parameters,
                )
            else:
                self.ddp_model = DDP(
                    self._av_wrapper,
                    find_unused_parameters=self.cfg.ddp_find_unused_parameters,
                )
        else:
            self.ddp_model = self._av_wrapper

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, eps=1e-5, weight_decay=1e-4)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.league = PFSPLeague(self.save_dir / "league", max_pool_size=30)
        self.co_sampler = COSampler(mode=self.cfg.co_mode)
        self.greedy = GreedyBot(seed=rank_seed + 999)

        all_maps = get_curriculum_maps(max_stage=self.cfg.map_stage, include_rot180=self.cfg.include_rot180)
        if self.cfg.map_stage >= 3:
            big_maps = [m for m in all_maps if (m.height >= 12 or m.width >= 12)]
            self.maps = big_maps if big_maps else all_maps
        else:
            self.maps = all_maps
        self.cpp_maps = [m.to_cpp() for m in self.maps]
        self.map_cap_props = [m.count_cap_limit_props() for m in self.maps]
        self.obs_h, self.obs_w = _compute_canvas_shape(self.maps)

        rank_threads = max(1, self.cfg.num_threads // self.world_size) if self.is_distributed else self.cfg.num_threads
        self.vec = aw_sim.VecEnv(self.cfg.num_envs, rank_threads, self.obs_h, self.obs_w)
        self.buf = RolloutBuffer(
            self.cfg.num_envs * self.cfg.steps_per_env,
            self.cfg.num_envs,
            self.obs_h,
            self.obs_w,
        )

        if self.is_main:
            gamma_txt = (
                f"turn_gamma={self.cfg.gamma_turn}"
                if self.cfg.use_turn_gamma
                else f"micro_gamma={self.cfg.gamma}"
            )
            print(
                f"[INFO] Map pool: {len(self.maps)} maps (stage<={self.cfg.map_stage}) | "
                f"Dynamic canvas: {self.obs_h}x{self.obs_w} (action_dim={self.vec.action_dim}, "
                f"gfeat={GLOBAL_FEAT_DIM}, {gamma_txt})",
                flush=True,
            )

        self.env_kind: List[str] = ["self"] * self.cfg.num_envs
        self.env_learner_side = np.zeros(self.cfg.num_envs, dtype=np.int32)
        self.env_pfsp_slot = np.full(self.cfg.num_envs, -1, dtype=np.int32)
        self.active_pfsp_entries: List[LeagueEntry] = []
        self.active_pfsp_nets: List[AdvanceWarsNet] = []

        self.update_idx = 0
        self.global_steps = 0
        self.elapsed_train_secs = 0.0
        self.best_greedy_wr = -1.0
        self.critic_warmup_remaining = max(0, int(self.cfg.critic_warmup_updates))

        self._assign_env_slots()
        for i in range(self.cfg.num_envs):
            self._reset_single_env(i)

    # ------------------------------------------------------------------
    # Distributed helpers
    # ------------------------------------------------------------------
    def _barrier(self) -> None:
        if self.is_distributed:
            dist.barrier()

    def _all_reduce_tensor(self, t: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
        if self.is_distributed:
            dist.all_reduce(t, op=op)
        return t

    def _broadcast_league_meta(self) -> None:
        if not self.is_distributed:
            return
        payload = [self.league.state_dict() if self.is_main else None]
        dist.broadcast_object_list(payload, src=0)
        if not self.is_main and payload[0] is not None:
            self.league.load_state_dict(payload[0])

    def _sync_pfsp_outcomes(self, local_outcomes: List[Tuple[str, float]]) -> None:
        if not self.is_distributed:
            for name, score in local_outcomes:
                self.league.record_outcome(name, score)
            return
        gathered: List[Optional[List[Tuple[str, float]]]] = [None for _ in range(self.world_size)]
        dist.all_gather_object(gathered, local_outcomes)
        for rank_outcomes in gathered:
            if rank_outcomes:
                for name, score in rank_outcomes:
                    self.league.record_outcome(name, score)

    def _broadcast_bool(self, flag: bool) -> bool:
        if not self.is_distributed:
            return flag
        t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=self.device)
        dist.broadcast(t, src=0)
        return bool(t.item())

    def sync_weights_from_rank0(self) -> None:
        if not self.is_distributed:
            return
        for p in self.model.parameters():
            dist.broadcast(p.data, src=0)
        for b in self.model.buffers():
            dist.broadcast(b.data, src=0)

    # ------------------------------------------------------------------
    # Schedules & dynamic match-setting domain randomization
    # ------------------------------------------------------------------
    def _current_shaping_alpha(self) -> float:
        frac = min(1.0, self.update_idx / max(1, self.cfg.total_updates))
        return self.cfg.shaping_alpha_start + frac * (self.cfg.shaping_alpha_end - self.cfg.shaping_alpha_start)

    def _current_lr_and_ent(self) -> Tuple[float, float]:
        frac = min(1.0, self.update_idx / max(1, self.cfg.total_updates))
        lr = self.cfg.lr + frac * (self.cfg.min_lr - self.cfg.lr)
        ent = self.cfg.ent_coef + frac * (self.cfg.ent_coef_end - self.cfg.ent_coef)
        return lr, ent

    def _make_env_cfg(self, map_idx: int) -> aw_sim.EnvConfig:
        alpha = self._current_shaping_alpha()
        spec = self.maps[map_idx]
        total_cap_props = self.map_cap_props[map_idx]

        ec = aw_sim.EnvConfig()
        ec.days_limit = self.cfg.days_limit
        ec.capture_limit = self.cfg.capture_limit if self.cfg.capture_limit > 0 else spec.capture_limit
        ec.income_base = 1000
        ec.starting_funds = -1  # Use map.initial_funds
        ec.units_limit = 0
        ec.powers_enabled = True
        ec.base_weather = aw_sim.WEATHER_CLEAR
        ec.w_income = self.cfg.base_w_income * alpha
        ec.w_army = self.cfg.base_w_army * alpha
        ec.w_cap = self.cfg.base_w_cap * alpha
        ec.draw_reward = self.cfg.draw_reward

        # Domain-randomize match settings in Stage 2/3 so the agent generalizes to challenger custom rules
        if self.cfg.randomize_rules and self.cfg.map_stage >= 2:
            if float(self.rng.random()) >= self.cfg.variant_rules_prob:
                # 70% Standard competitive distribution
                if self.cfg.capture_limit == 0 and total_cap_props >= 12 and float(self.rng.random()) < 0.35:
                    frac_cap = float(self.rng.uniform(0.62, 0.78))
                    ec.capture_limit = max(8, int(round(total_cap_props * frac_cap)))
                ec.days_limit = int(self.rng.choice([30, 35, 40, 45, 50])) if self.cfg.map_stage >= 3 else self.cfg.days_limit
            else:
                # 30% Challenger custom-settings variants
                if total_cap_props >= 10 and float(self.rng.random()) < 0.60:
                    frac_cap = float(self.rng.uniform(0.55, 0.85))
                    ec.capture_limit = max(6, int(round(total_cap_props * frac_cap)))
                ec.days_limit = int(self.rng.choice([15, 20, 25, 30, 40, 50]))
                if float(self.rng.random()) < 0.35:
                    ec.income_base = int(self.rng.choice([1000, 1500, 2000]))
                if float(self.rng.random()) < 0.30:
                    ec.starting_funds = int(self.rng.choice([0, 1000, 2000, 3000, 5000]))
                if float(self.rng.random()) < 0.20:
                    ec.units_limit = int(self.rng.choice([20, 30, 40, 50]))
                if float(self.rng.random()) < 0.15:
                    ec.powers_enabled = False
                if float(self.rng.random()) < 0.12:
                    ec.base_weather = int(self.rng.choice([aw_sim.WEATHER_RAIN, aw_sim.WEATHER_SNOW]))
        return ec

    def _assign_env_slots(self) -> None:
        n = self.cfg.num_envs
        n_greedy = int(round(n * self.cfg.greedy_frac))
        n_pfsp = int(round(n * self.cfg.pfsp_frac)) if len(self.league) > 0 else 0
        n_self = max(1, n - n_greedy - n_pfsp)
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
        self.vec.reset_env(i, self.cpp_maps[m_idx], co0, co1, self._make_env_cfg(m_idx))
        self.buf.clear_env_cursors(i)

    # ------------------------------------------------------------------
    # Rollout & PPO update
    # ------------------------------------------------------------------
    def collect_rollout(self) -> Dict[str, float]:
        self.model.eval()
        self.buf.reset()
        n = self.cfg.num_envs
        ep_finished = 0
        greedy_wins = 0
        greedy_games = 0
        pfsp_wins = 0
        pfsp_games = 0
        local_pfsp_outcomes: List[Tuple[str, float]] = []

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(self.cfg.steps_per_env):
                obs, gfeat, co_ids, phases, masks, cur_p = self.vec.observe_batch()
                actions = np.zeros(n, dtype=np.int32)

                learner_idx: List[int] = []
                pfsp_groups: Dict[int, List[int]] = {}
                greedy_idx: List[int] = []

                for i in range(n):
                    kind = self.env_kind[i]
                    if kind == "self" or int(cur_p[i]) == int(self.env_learner_side[i]):
                        learner_idx.append(i)
                    elif (
                        kind == "pfsp"
                        and self.env_pfsp_slot[i] >= 0
                        and self.env_pfsp_slot[i] < len(self.active_pfsp_nets)
                    ):
                        pfsp_groups.setdefault(int(self.env_pfsp_slot[i]), []).append(i)
                    else:
                        greedy_idx.append(i)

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
                            env_i,
                            int(cur_p[env_i]),
                            obs[env_i],
                            gfeat[env_i],
                            co_ids[env_i],
                            int(phases[env_i]),
                            masks[env_i],
                            a,
                            float(lp_np[k]),
                            float(val_np[k]),
                        )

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

                for env_i in greedy_idx:
                    actions[env_i] = self.greedy.act(
                        obs[env_i], gfeat[env_i], co_ids[env_i], int(phases[env_i]), masks[env_i]
                    )

                r_p0, _, dones, _, winners, _ = self.vec.step_batch(actions)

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
                            local_pfsp_outcomes.append((self.active_pfsp_entries[self.env_pfsp_slot[i]].name, score))
                        self._reset_single_env(i)

            obs_e, gf_e, co_e, ph_e, _, cur_e = self.vec.observe_batch()
            t_obs = torch.from_numpy(obs_e).to(self.device)
            t_gf = torch.from_numpy(gf_e).to(self.device)
            t_co = torch.from_numpy(co_e).to(self.device, dtype=torch.long)
            t_ph = torch.from_numpy(ph_e).to(self.device, dtype=torch.long)
            with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                _, v_boot_t = self.model(t_obs, t_gf, t_co, t_ph)
            v_boot = v_boot_t.float().cpu().numpy()

        self.buf.compute_gae(
            v_boot,
            cur_e,
            self.cfg.gamma,
            self.cfg.gae_lambda,
            use_turn_gamma=self.cfg.use_turn_gamma,
            gamma_turn=self.cfg.gamma_turn,
        )
        self._sync_pfsp_outcomes(local_pfsp_outcomes)

        dt = time.perf_counter() - t0
        local_steps = n * self.cfg.steps_per_env
        stats = torch.tensor(
            [
                float(local_steps),
                float(self.buf.size),
                float(ep_finished),
                float(greedy_wins),
                float(greedy_games),
                float(pfsp_wins),
                float(pfsp_games),
            ],
            dtype=torch.float64,
            device=self.device,
        )
        self._all_reduce_tensor(stats, op=dist.ReduceOp.SUM)
        dt_t = torch.tensor([dt], dtype=torch.float64, device=self.device)
        self._all_reduce_tensor(dt_t, op=dist.ReduceOp.MAX)

        total_steps = int(stats[0].item())
        self.global_steps += total_steps
        max_dt = float(dt_t.item())
        g_wins, g_games = stats[3].item(), stats[4].item()
        p_wins, p_games = stats[5].item(), stats[6].item()

        return {
            "rollout_sec": max_dt,
            "rollout_sps": total_steps / max(1e-6, max_dt),
            "transitions": float(stats[1].item()),
            "ep_finished": float(stats[2].item()),
            "train_greedy_wr": (g_wins / g_games) if g_games > 0 else float("nan"),
            "train_pfsp_wr": (p_wins / p_games) if p_games > 0 else float("nan"),
        }

    def ppo_update(self) -> Dict[str, float]:
        self.ddp_model.train()
        lr, ent_coef = self._current_lr_and_ent()
        in_warmup = self.critic_warmup_remaining > 0
        eff_lr = (0.35 * lr) if in_warmup else lr
        for pg in self.optimizer.param_groups:
            pg["lr"] = eff_lr

        n = self.buf.size
        valid_starts = [s for s in range(0, n, self.cfg.minibatch_size) if min(self.cfg.minibatch_size, n - s) >= 8]

        nb_t = torch.tensor([len(valid_starts)], dtype=torch.int64, device=self.device)
        self._all_reduce_tensor(nb_t, op=dist.ReduceOp.MIN)
        num_batches = int(nb_t.item())

        if num_batches == 0:
            return {
                "update_sec": 0.0,
                "lr": eff_lr,
                "shaping_alpha": self._current_shaping_alpha(),
                "pg_loss": 0.0,
                "v_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clipfrac": 0.0,
                "explained_var": 0.0,
            }

        adv = self.buf.advantages[:n]
        ret = self.buf.returns[:n]
        val_old = self.buf.values[:n]
        err = ret - val_old

        moments = torch.tensor(
            [
                float(n),
                float(np.sum(adv, dtype=np.float64)),
                float(np.sum(adv.astype(np.float64) ** 2)),
                float(np.sum(ret, dtype=np.float64)),
                float(np.sum(ret.astype(np.float64) ** 2)),
                float(np.sum(err, dtype=np.float64)),
                float(np.sum(err.astype(np.float64) ** 2)),
            ],
            dtype=torch.float64,
            device=self.device,
        )
        self._all_reduce_tensor(moments, op=dist.ReduceOp.SUM)
        tot_n = max(1.0, moments[0].item())
        adv_mean = moments[1].item() / tot_n
        adv_var = max(0.0, moments[2].item() / tot_n - adv_mean * adv_mean)
        ret_mean = moments[3].item() / tot_n
        var_y = max(0.0, moments[4].item() / tot_n - ret_mean * ret_mean)
        err_mean = moments[5].item() / tot_n
        var_err = max(0.0, moments[6].item() / tot_n - err_mean * err_mean)
        explained_var = 0.0 if var_y < 1e-8 else float(1.0 - var_err / var_y)

        adv_norm = ((adv - adv_mean) / (np.sqrt(adv_var) + 1e-8)).astype(np.float32, copy=False)

        pg_losses, v_losses, entropies, kls, clipfracs = [], [], [], [], []
        t0 = time.perf_counter()
        early_stop = False

        for _ in range(self.cfg.ppo_epochs):
            perm = self.rng.permutation(n)
            for bi in range(num_batches):
                start = valid_starts[bi]
                mb = perm[start : start + self.cfg.minibatch_size]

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
                    _, new_lp, entropy, new_val = self.ddp_model(
                        b_obs, b_gf, b_co, b_ph, b_mk, action=b_act
                    )

                log_ratio = new_lp - b_old_lp
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                    clipfrac_t = ((ratio - 1.0).abs() > self.cfg.clip_coef).float().mean()

                pg_loss1 = -b_adv * ratio
                pg_loss2 = -b_adv * torch.clamp(ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_clipped = b_old_v + torch.clamp(new_val - b_old_v, -self.cfg.clip_coef, self.cfg.clip_coef)
                v_loss = 0.5 * torch.max((new_val - b_ret) ** 2, (v_clipped - b_ret) ** 2).mean()

                ent_loss = entropy.mean()
                if in_warmup:
                    # KL-anchored critic warmup after --transfer: adapts critic & FiLM to new
                    # maps/COs while anchoring policy logits to transferred weights.
                    kl_anchor = 0.5 * (new_lp - b_old_lp).pow(2).mean()
                    loss = self.cfg.vf_coef * v_loss + 2.0 * kl_anchor
                else:
                    loss = pg_loss + self.cfg.vf_coef * v_loss - ent_coef * ent_loss

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                if self.is_distributed:
                    dist.all_reduce(approx_kl_t, op=dist.ReduceOp.AVG)
                approx_kl = approx_kl_t.item()

                pg_losses.append(0.0 if in_warmup else pg_loss.item())
                v_losses.append(v_loss.item())
                entropies.append(ent_loss.item())
                kls.append(approx_kl)
                clipfracs.append(clipfrac_t.item())

                if not in_warmup and self.cfg.target_kl > 0 and approx_kl > 1.5 * self.cfg.target_kl:
                    early_stop = True
                    break
            if early_stop:
                break

        if in_warmup:
            self.critic_warmup_remaining = max(0, self.critic_warmup_remaining - 1)

        dt = time.perf_counter() - t0
        metrics = torch.tensor(
            [
                float(np.mean(pg_losses)) if pg_losses else 0.0,
                float(np.mean(v_losses)) if v_losses else 0.0,
                float(np.mean(entropies)) if entropies else 0.0,
                float(np.mean(kls)) if kls else 0.0,
                float(np.mean(clipfracs)) if clipfracs else 0.0,
                dt,
            ],
            dtype=torch.float64,
            device=self.device,
        )
        if self.is_distributed:
            dist.all_reduce(metrics, op=dist.ReduceOp.AVG)

        return {
            "update_sec": float(metrics[5].item()),
            "lr": eff_lr,
            "shaping_alpha": self._current_shaping_alpha(),
            "pg_loss": float(metrics[0].item()),
            "v_loss": float(metrics[1].item()),
            "entropy": float(metrics[2].item()),
            "approx_kl": float(metrics[3].item()),
            "clipfrac": float(metrics[4].item()),
            "explained_var": explained_var,
        }

    # ------------------------------------------------------------------
    # Checkpointing & transfer (rank-0 safe writes, resolution-independent)
    # ------------------------------------------------------------------
    def save_checkpoint(self, filename: str = "latest.pt") -> Path:
        path = self.save_dir / filename
        if not self.is_main:
            return path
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
            "critic_warmup_remaining": self.critic_warmup_remaining,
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
        ckpt_path = Path(ckpt_path)

        if self.is_main:
            src_league = Path(copy_league_from) if copy_league_from else (ckpt_path.parent / "league")
            if src_league.exists() and src_league.resolve() != self.league.league_dir.resolve():
                self.league.league_dir.mkdir(parents=True, exist_ok=True)
                for f in src_league.glob("*.pt"):
                    dst = self.league.league_dir / f.name
                    if not dst.exists():
                        shutil.copy2(f, dst)
        self._barrier()

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        if not weights_only_transfer:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scaler_state" in ckpt and self.use_amp:
                self.scaler.load_state_dict(ckpt["scaler_state"])
            self.update_idx = int(ckpt["update_idx"])
            self.global_steps = int(ckpt["global_steps"])
            self.elapsed_train_secs = float(ckpt.get("elapsed_train_secs", 0.0))
            self.best_greedy_wr = float(ckpt.get("best_greedy_wr", -1.0))
            self.critic_warmup_remaining = int(ckpt.get("critic_warmup_remaining", 0))

        if "league_meta" in ckpt and not weights_only_transfer:
            self.league.load_state_dict(ckpt["league_meta"])
            self._refresh_active_pfsp()

        self._barrier()

    def transfer_from(self, ckpt_path: str | Path) -> None:
        ckpt = torch.load(Path(ckpt_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        # Automatically warm up critic on stage transfer so new maps/COs don't shred pretrained policy
        self.critic_warmup_remaining = max(int(self.cfg.critic_warmup_updates), 15)
        if self.is_main:
            self.league.add_checkpoint(self.model, 0)
            print(
                f"[INFO] Enabled {self.critic_warmup_remaining}-update KL-anchored critic warmup for transfer.",
                flush=True,
            )
        self._barrier()
        self._broadcast_league_meta()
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

            if self.update_idx % self.cfg.league_save_every == 0:
                if self.is_main:
                    self.league.add_checkpoint(self.model, self.update_idx)
                self._barrier()
                self._broadcast_league_meta()
                if len(self.active_pfsp_nets) == 0:
                    self._refresh_active_pfsp()

            if self.update_idx % self.cfg.eval_every == 0 or self.update_idx == self.cfg.total_updates:
                if self.is_main:
                    eval_maps = get_curriculum_maps(max_stage=self.cfg.map_stage, include_rot180=False)
                    if self.cfg.map_stage >= 3:
                        big_eval = [m for m in eval_maps if (m.height >= 12 or m.width >= 12)]
                        if big_eval:
                            eval_maps = big_eval
                        # Rotate/shuffle eval maps per update so every AWBW map gets tested & replayed
                        ev_rng = np.random.default_rng(self.cfg.seed + self.update_idx * 97)
                        eval_maps = [eval_maps[i] for i in ev_rng.permutation(len(eval_maps))]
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

                    ood_maps = get_eval_maps()
                    if self.cfg.map_stage >= 3 and ood_maps:
                        ood_stats = evaluate_vs_greedy(
                            self.model,
                            ood_maps,
                            self.co_sampler,
                            self.device,
                            games=min(len(ood_maps), self.cfg.eval_games),
                            days_limit=self.cfg.days_limit,
                            capture_limit=self.cfg.capture_limit,
                            seed=self.cfg.seed + 50000 + self.update_idx,
                            replay_path=None,
                        )
                        log_row["ood_greedy_wr"] = ood_stats["greedy_wr"]

                    if e_stats["greedy_wr"] >= self.best_greedy_wr:
                        self.best_greedy_wr = e_stats["greedy_wr"]
                        self.save_checkpoint("best.pt")
                self._barrier()

            if self.is_main:
                clean_row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in log_row.items()}
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(clean_row) + "\n")

                eval_txt = (
                    f" | EvalGreedy={log_row['greedy_wr']*100:.1f}% (avgDay={log_row['greedy_avg_days']:.1f})"
                    if "greedy_wr" in log_row
                    else ""
                )
                if "ood_greedy_wr" in log_row:
                    eval_txt += f" | OOD={log_row['ood_greedy_wr']*100:.1f}%"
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
            if self.is_main and (now - last_ckpt_time) >= self.cfg.checkpoint_every_min * 60.0:
                self.save_checkpoint("latest.pt")
                last_ckpt_time = now

            hit_wall = (
                self.is_main
                and self.cfg.max_wall_minutes > 0
                and (now - session_start) >= self.cfg.max_wall_minutes * 60.0
            )
            if self._broadcast_bool(hit_wall):
                if self.is_main:
                    print(
                        f"[INFO] Hit max_wall_minutes={self.cfg.max_wall_minutes}; saving & exiting cleanly.",
                        flush=True,
                    )
                    self.save_checkpoint("latest.pt")
                self._barrier()
                return last_log

        if self.is_main:
            self.save_checkpoint("latest.pt")
        self._barrier()
        return last_log
