from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import aw_sim

OBS_CHANNELS: int = aw_sim.OBS_CHANNELS        # 62
GLOBAL_FEAT_DIM: int = aw_sim.GLOBAL_FEAT_DIM  # 58 (24 me + 24 opp + 10 dynamic match-rule features)
MAX_MAP_H: int = aw_sim.MAX_MAP_H              # Compile-time storage ceiling (36)
MAX_MAP_W: int = aw_sim.MAX_MAP_W              # Compile-time storage ceiling (36)
MAX_TILES: int = MAX_MAP_H * MAX_MAP_W
ACTION_DIM: int = aw_sim.ACTION_DIM            # Max-canvas action dim
NUM_UNITS: int = aw_sim.NUM_UNITS              # 22
NUM_COS: int = aw_sim.NUM_COS                  # 28
NUM_PHASES: int = 5
NON_SPATIAL_DIM: int = getattr(aw_sim, "NON_SPATIAL_DIM", ACTION_DIM - MAX_TILES)  # 17


@dataclass
class ModelConfig:
    channels: int = 128
    num_res_blocks: int = 6
    attn_heads: int = 4
    co_emb_dim: int = 16
    phase_emb_dim: int = 16
    cond_dim: int = 128
    gn_groups: int = 8
    rope_theta: float = 100.0
    use_coord_planes: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _ortho_init(layer: nn.Module, gain: float = 1.0) -> nn.Module:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    return layer


def _apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies 2D rotary embeddings to Q or K of shape (B, heads, H*W, head_dim)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class FiLMResBlock(nn.Module):
    """Pre-norm residual conv block modulated by CO/phase/match-rules FiLM parameters."""

    def __init__(self, channels: int, cond_dim: int, gn_groups: int = 8):
        super().__init__()
        self.gn1 = nn.GroupNorm(gn_groups, channels)
        self.conv1 = _ortho_init(nn.Conv2d(channels, channels, 3, padding=1, bias=False), gain=1.4142)
        self.gn2 = nn.GroupNorm(gn_groups, channels)
        self.conv2 = _ortho_init(nn.Conv2d(channels, channels, 3, padding=1, bias=False), gain=1.4142)
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, in_bounds: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.gn1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.gn2(h) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.conv2(F.silu(h))
        return (x + h) * in_bounds


class SpatialSelfAttention(nn.Module):
    """Resolution-agnostic 2D multi-head self-attention with 2D RoPE and in_bounds masking.

    Zero size-dependent parameters: runs natively on any (H, W) board grid.
    """

    def __init__(self, channels: int, num_heads: int = 4, rope_theta: float = 100.0):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        assert self.head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"

        axis_dim = self.head_dim // 2
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._rope_cache: Dict[Tuple[int, int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

        self.norm1 = nn.LayerNorm(channels)
        self.qkv = _ortho_init(nn.Linear(channels, channels * 3, bias=False), gain=1.0)
        self.proj = _ortho_init(nn.Linear(channels, channels), gain=1.0)

        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            _ortho_init(nn.Linear(channels, channels * 2), gain=1.4142),
            nn.SiLU(),
            _ortho_init(nn.Linear(channels * 2, channels), gain=1.0),
        )

    def _get_rope_cos_sin(
        self, h: int, w: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (h, w, device, dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached

        inv_f = self.inv_freq.to(device=device, dtype=torch.float32)
        ys = torch.arange(h, device=device, dtype=torch.float32)
        xs = torch.arange(w, device=device, dtype=torch.float32)

        angles_y = torch.outer(ys, inv_f)[:, None, :].expand(h, w, -1)
        angles_x = torch.outer(xs, inv_f)[None, :, :].expand(h, w, -1)
        angles = torch.cat([angles_y, angles_x], dim=-1).reshape(1, 1, h * w, -1)

        cos = angles.cos().to(dtype=dtype)
        sin = angles.sin().to(dtype=dtype)
        if len(self._rope_cache) > 32:
            self._rope_cache.clear()
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def forward(self, x: torch.Tensor, in_bounds: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        num_tiles = h * w
        tokens = x.flatten(2).transpose(1, 2)

        qkv = self.qkv(self.norm1(tokens))
        qkv = qkv.view(b, num_tiles, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        cos, sin = self._get_rope_cos_sin(h, w, x.device, q.dtype)
        q = _apply_rope_2d(q, cos, sin)
        k = _apply_rope_2d(k, cos, sin)

        valid_keys = in_bounds.flatten(1) > 0.5
        attn_mask = valid_keys[:, None, None, :]

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, num_tiles, c)

        tokens = tokens + self.proj(attn_out)
        tokens = tokens + self.ffn(self.norm2(tokens))
        out = tokens.transpose(1, 2).view(b, c, h, w)
        return out * in_bounds


class AdvanceWarsNet(nn.Module):
    """Size- & rules-agnostic CO-conditioned FiLM ResNet + 2D RoPE Attention Actor-Critic.

    Handles any spatial board shape (B, 62, H, W) dynamically and emits (B, H*W + 17) logits.
    """

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg.channels

        self.co_emb = nn.Embedding(NUM_COS, self.cfg.co_emb_dim)
        self.phase_emb = nn.Embedding(NUM_PHASES, self.cfg.phase_emb_dim)
        raw_cond_dim = GLOBAL_FEAT_DIM + 2 * self.cfg.co_emb_dim + self.cfg.phase_emb_dim
        self.cond_mlp = nn.Sequential(
            _ortho_init(nn.Linear(raw_cond_dim, self.cfg.cond_dim), gain=1.4142),
            nn.LayerNorm(self.cfg.cond_dim),
            nn.SiLU(),
            _ortho_init(nn.Linear(self.cfg.cond_dim, self.cfg.cond_dim), gain=1.4142),
            nn.LayerNorm(self.cfg.cond_dim),
            nn.SiLU(),
        )

        stem_in_ch = OBS_CHANNELS + (2 if self.cfg.use_coord_planes else 0)
        self.stem = nn.Sequential(
            _ortho_init(nn.Conv2d(stem_in_ch, c, 3, padding=1, bias=False), gain=1.4142),
            nn.GroupNorm(self.cfg.gn_groups, c),
            nn.SiLU(),
        )
        mid = self.cfg.num_res_blocks // 2
        self.blocks_pre = nn.ModuleList(
            [FiLMResBlock(c, self.cfg.cond_dim, self.cfg.gn_groups) for _ in range(mid)]
        )
        self.attn_mid = SpatialSelfAttention(c, self.cfg.attn_heads, rope_theta=self.cfg.rope_theta)
        self.blocks_post = nn.ModuleList(
            [FiLMResBlock(c, self.cfg.cond_dim, self.cfg.gn_groups) for _ in range(self.cfg.num_res_blocks - mid)]
        )
        self.attn_end = SpatialSelfAttention(c, self.cfg.attn_heads, rope_theta=self.cfg.rope_theta)
        self.final_norm = nn.GroupNorm(self.cfg.gn_groups, c)

        self.register_buffer("_phase_to_spatial", torch.tensor([0, 0, 1, 2, 3], dtype=torch.long), persistent=False)
        self.spatial_head = _ortho_init(nn.Conv2d(c, 4, kernel_size=1), gain=0.01)

        head_ctx_dim = 4 * c + self.cfg.cond_dim
        self.non_spatial_head = nn.Sequential(
            _ortho_init(nn.Linear(head_ctx_dim, c), gain=1.4142),
            nn.SiLU(),
            _ortho_init(nn.Linear(c, NON_SPATIAL_DIM), gain=0.01),
        )
        self.build_head = nn.Sequential(
            _ortho_init(nn.Linear(head_ctx_dim, c), gain=1.4142),
            nn.SiLU(),
            _ortho_init(nn.Linear(c, NUM_UNITS), gain=0.01),
        )

        val_in_dim = 2 * c + self.cfg.cond_dim
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(val_in_dim, c), gain=1.4142),
            nn.SiLU(),
            _ortho_init(nn.Linear(c, 1), gain=1.0),
        )

    @staticmethod
    def _normalized_coord_planes(in_bounds: torch.Tensor) -> torch.Tensor:
        """Per-sample normalized (y, x) in [-1, 1] over each map's true unpadded extent."""
        b, _, h, w = in_bounds.shape
        device, dtype = in_bounds.device, in_bounds.dtype
        actual_h = in_bounds[:, 0, :, 0].sum(dim=-1).clamp(min=2.0)
        actual_w = in_bounds[:, 0, 0, :].sum(dim=-1).clamp(min=2.0)

        ys = torch.arange(h, device=device, dtype=dtype).view(1, 1, h, 1)
        xs = torch.arange(w, device=device, dtype=dtype).view(1, 1, 1, w)
        y_norm = (2.0 * ys / (actual_h.view(b, 1, 1, 1) - 1.0) - 1.0) * in_bounds
        x_norm = (2.0 * xs / (actual_w.view(b, 1, 1, 1) - 1.0) - 1.0) * in_bounds
        return torch.cat([y_norm, x_norm], dim=1)

    def forward(
        self,
        obs: torch.Tensor,     # (B, 62, H, W) float
        gfeat: torch.Tensor,   # (B, 58) float
        co_ids: torch.Tensor,  # (B, 2) long
        phase: torch.Tensor,   # (B,) long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = obs.shape
        num_tiles = h * w
        action_dim = num_tiles + NON_SPATIAL_DIM
        in_bounds = obs[:, 0:1, :, :]

        co_me = self.co_emb(co_ids[:, 0])
        co_opp = self.co_emb(co_ids[:, 1])
        ph_e = self.phase_emb(phase)
        cond = self.cond_mlp(torch.cat([gfeat, co_me, co_opp, ph_e], dim=-1))

        stem_in = torch.cat([obs, self._normalized_coord_planes(in_bounds)], dim=1) if self.cfg.use_coord_planes else obs
        x = self.stem(stem_in) * in_bounds
        for blk in self.blocks_pre:
            x = blk(x, cond, in_bounds)
        x = self.attn_mid(x, in_bounds)
        for blk in self.blocks_post:
            x = blk(x, cond, in_bounds)
        x = self.attn_end(x, in_bounds)
        x = F.silu(self.final_norm(x)) * in_bounds

        tile_count = in_bounds.sum(dim=(2, 3)).clamp(min=1.0)
        mean_pool = x.sum(dim=(2, 3)) / tile_count
        max_pool = x.masked_fill(in_bounds < 0.5, -1e4).amax(dim=(2, 3))

        sel_a_feat = (x * obs[:, 54:55, :, :]).sum(dim=(2, 3))
        sel_d_feat = (x * obs[:, 55:56, :, :]).sum(dim=(2, 3))
        head_ctx = torch.cat([mean_pool, max_pool, sel_a_feat, sel_d_feat, cond], dim=-1)

        spatial_all = self.spatial_head(x).flatten(2)
        sp_idx = self._phase_to_spatial[phase]
        spatial_logits = spatial_all[torch.arange(b, device=obs.device), sp_idx]
        non_spatial_logits = self.non_spatial_head(head_ctx)
        logits = torch.cat([spatial_logits, non_spatial_logits], dim=-1)

        build_logits = self.build_head(head_ctx)
        build_padded = F.pad(build_logits, (0, action_dim - NUM_UNITS))
        logits = torch.where((phase == 1).unsqueeze(-1), build_padded, logits)

        val_ctx = torch.cat([mean_pool, max_pool, cond], dim=-1)
        value = self.value_head(val_ctx).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        gfeat: torch.Tensor,
        co_ids: torch.Tensor,
        phase: torch.Tensor,
        mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (action, log_prob, entropy, value) in float32 with strict illegal masking."""
        logits, value = self.forward(obs, gfeat, co_ids, phase)
        mask_bool = mask.bool()

        masked_logits = logits.float().masked_fill(~mask_bool, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = log_probs.exp()

        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                safe_probs = probs * mask_bool.float()
                safe_probs = safe_probs / safe_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                action = torch.multinomial(safe_probs, num_samples=1).squeeze(-1)

        chosen_log_prob = log_probs.gather(-1, action.long().unsqueeze(-1)).squeeze(-1)
        safe_lp = torch.where(mask_bool, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_lp).sum(dim=-1)
        return action, chosen_log_prob, entropy, value.float()
