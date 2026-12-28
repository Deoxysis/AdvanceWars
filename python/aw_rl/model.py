from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import aw_sim

OBS_CHANNELS: int = aw_sim.OBS_CHANNELS        # 62
GLOBAL_FEAT_DIM: int = aw_sim.GLOBAL_FEAT_DIM  # 48
ACTION_DIM: int = aw_sim.ACTION_DIM            # 417
MAX_MAP_H: int = aw_sim.MAX_MAP_H              # 20
MAX_MAP_W: int = aw_sim.MAX_MAP_W              # 20
MAX_TILES: int = MAX_MAP_H * MAX_MAP_W         # 400
NUM_UNITS: int = aw_sim.NUM_UNITS              # 22
NUM_COS: int = aw_sim.NUM_COS                  # 28
NUM_PHASES: int = 5
NON_SPATIAL_DIM: int = ACTION_DIM - MAX_TILES  # 17


@dataclass
class ModelConfig:
    channels: int = 128
    num_res_blocks: int = 6
    attn_heads: int = 4
    co_emb_dim: int = 16
    phase_emb_dim: int = 16
    cond_dim: int = 128
    gn_groups: int = 8

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)


def _ortho_init(layer: nn.Module, gain: float = 1.0) -> nn.Module:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    return layer


class FiLMResBlock(nn.Module):
    """Pre-norm residual conv block modulated by CO/phase FiLM parameters."""

    def __init__(self, channels: int, cond_dim: int, gn_groups: int = 8):
        super().__init__()
        self.gn1 = nn.GroupNorm(gn_groups, channels)
        self.conv1 = _ortho_init(nn.Conv2d(channels, channels, 3, padding=1, bias=False), gain=1.4142)
        self.gn2 = nn.GroupNorm(gn_groups, channels)
        self.conv2 = _ortho_init(nn.Conv2d(channels, channels, 3, padding=1, bias=False), gain=1.4142)
        self.film = nn.Linear(cond_dim, channels * 2)
        # Zero-init FiLM so residual pathway starts clean and stable
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, in_bounds: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.gn1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.gn2(h) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.conv2(F.silu(h))
        return (x + h) * in_bounds


class SpatialSelfAttention(nn.Module):
    """2D multi-head self-attention over 20x20 grid with in_bounds key masking."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.pos_emb = nn.Parameter(torch.zeros(1, MAX_TILES, channels))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        self.norm1 = nn.LayerNorm(channels)
        self.qkv = _ortho_init(nn.Linear(channels, channels * 3, bias=False), gain=1.0)
        self.proj = _ortho_init(nn.Linear(channels, channels), gain=1.0)

        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            _ortho_init(nn.Linear(channels, channels * 2), gain=1.4142),
            nn.SiLU(),
            _ortho_init(nn.Linear(channels * 2, channels), gain=1.0),
        )

    def forward(self, x: torch.Tensor, in_bounds: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, 400, C)
        t_in = tokens + self.pos_emb

        qkv = self.qkv(self.norm1(t_in))
        qkv = qkv.view(b, MAX_TILES, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # True = valid key to attend to; out-of-bounds tiles are never attended to
        valid_keys = in_bounds.flatten(1) > 0.5  # (B, 400)
        attn_mask = valid_keys[:, None, None, :]  # (B, 1, 1, 400)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, MAX_TILES, c)

        tokens = tokens + self.proj(attn_out)
        tokens = tokens + self.ffn(self.norm2(tokens))
        out = tokens.transpose(1, 2).view(b, c, h, w)
        return out * in_bounds


class AdvanceWarsNet(nn.Module):
    """CO-conditioned spatial ResNet + Self-Attention Actor-Critic for Advance Wars."""

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg.channels

        # 1. CO & Phase Conditioning Encoder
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

        # 2. Spatial Stem + FiLM ResNet + Mid/End Spatial Self-Attention
        self.stem = nn.Sequential(
            _ortho_init(nn.Conv2d(OBS_CHANNELS, c, 3, padding=1, bias=False), gain=1.4142),
            nn.GroupNorm(self.cfg.gn_groups, c),
            nn.SiLU(),
        )
        mid = self.cfg.num_res_blocks // 2
        self.blocks_pre = nn.ModuleList(
            [FiLMResBlock(c, self.cfg.cond_dim, self.cfg.gn_groups) for _ in range(mid)]
        )
        self.attn_mid = SpatialSelfAttention(c, self.cfg.attn_heads)
        self.blocks_post = nn.ModuleList(
            [FiLMResBlock(c, self.cfg.cond_dim, self.cfg.gn_groups) for _ in range(self.cfg.num_res_blocks - mid)]
        )
        self.attn_end = SpatialSelfAttention(c, self.cfg.attn_heads)
        self.final_norm = nn.GroupNorm(self.cfg.gn_groups, c)

        # 3. Policy Heads (4 spatial channels for Phases 0, 2, 3, 4; dedicated heads for global & build)
        self.register_buffer("_phase_to_spatial", torch.tensor([0, 0, 1, 2, 3], dtype=torch.long), persistent=False)
        self.spatial_head = _ortho_init(nn.Conv2d(c, 4, kernel_size=1), gain=0.01)

        # Context for non-spatial (400..416) & build (0..21) decisions:
        # [masked_mean(C), masked_max(C), selected_actor_feat(C), selected_dest_feat(C), cond(cond_dim)]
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

        # 4. Scalar Value Head
        val_in_dim = 2 * c + self.cfg.cond_dim
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(val_in_dim, c), gain=1.4142),
            nn.SiLU(),
            _ortho_init(nn.Linear(c, 1), gain=1.0),
        )

    def forward(
        self,
        obs: torch.Tensor,     # (B, 62, 20, 20) float
        gfeat: torch.Tensor,   # (B, 48) float
        co_ids: torch.Tensor,  # (B, 2) long
        phase: torch.Tensor,   # (B,) long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = obs.shape[0]
        in_bounds = obs[:, 0:1, :, :]  # (B, 1, 20, 20)

        # Conditioning vector
        co_me = self.co_emb(co_ids[:, 0])
        co_opp = self.co_emb(co_ids[:, 1])
        ph_e = self.phase_emb(phase)
        cond = self.cond_mlp(torch.cat([gfeat, co_me, co_opp, ph_e], dim=-1))

        # Spatial backbone
        x = self.stem(obs) * in_bounds
        for blk in self.blocks_pre:
            x = blk(x, cond, in_bounds)
        x = self.attn_mid(x, in_bounds)
        for blk in self.blocks_post:
            x = blk(x, cond, in_bounds)
        x = self.attn_end(x, in_bounds)
        x = F.silu(self.final_norm(x)) * in_bounds

        # Masked global mean + max pooling over valid map tiles
        tile_count = in_bounds.sum(dim=(2, 3)).clamp(min=1.0)  # (B, 1)
        mean_pool = x.sum(dim=(2, 3)) / tile_count             # (B, C)
        max_pool = x.masked_fill(in_bounds < 0.5, -1e4).amax(dim=(2, 3))

        # Gather exact spatial features at selected_actor (ch 54) and selected_dest (ch 55)
        sel_a_feat = (x * obs[:, 54:55, :, :]).sum(dim=(2, 3))
        sel_d_feat = (x * obs[:, 55:56, :, :]).sum(dim=(2, 3))
        head_ctx = torch.cat([mean_pool, max_pool, sel_a_feat, sel_d_feat, cond], dim=-1)

        # Spatial logits (0..399) selected by phase + non-spatial logits (400..416)
        spatial_all = self.spatial_head(x).flatten(2)  # (B, 4, 400)
        sp_idx = self._phase_to_spatial[phase]
        spatial_logits = spatial_all[torch.arange(b, device=obs.device), sp_idx]  # (B, 400)
        non_spatial_logits = self.non_spatial_head(head_ctx)                      # (B, 17)
        logits = torch.cat([spatial_logits, non_spatial_logits], dim=-1)          # (B, 417)

        # Phase 1 (BUILD_UNIT): overwrite slots 0..21 with dedicated unit-build logits
        is_build = (phase == 1)
        if is_build.any():
            build_logits = self.build_head(head_ctx)  # (B, 22)
            build_padded = F.pad(build_logits, (0, ACTION_DIM - NUM_UNITS))
            logits = torch.where(is_build.unsqueeze(-1), build_padded, logits)

        # Scalar value estimate
        val_ctx = torch.cat([mean_pool, max_pool, cond], dim=-1)
        value = self.value_head(val_ctx).squeeze(-1)  # (B,)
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

        # Always compute masked distribution in float32 for AMP stability
        masked_logits = logits.float().masked_fill(~mask_bool, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = log_probs.exp()

        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                # Re-zero masked entries strictly before multinomial sampling
                safe_probs = probs * mask_bool.float()
                safe_probs = safe_probs / safe_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                action = torch.multinomial(safe_probs, num_samples=1).squeeze(-1)

        chosen_log_prob = log_probs.gather(-1, action.long().unsqueeze(-1)).squeeze(-1)
        safe_lp = torch.where(mask_bool, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_lp).sum(dim=-1)
        return action, chosen_log_prob, entropy, value.float()