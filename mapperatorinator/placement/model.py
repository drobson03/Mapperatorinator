"""Full-Song Bidirectional 2D Placement DiT v2 with Dual RoPE, Fourier Coords, Style CFG, and Packed FlexAttention.

Supports two mathematically equivalent execution paths:
1. Unpacked batched `(B, N)` with PyTorch SDPA (used for inference / CFG sampling / unit tests).
2. Fixed-length sequence-packed `(1, T_pack)` with `flex_attention` block-diagonal `BlockMask`,
   per-song `doc_id` AdaLN modulation, and per-song `pos_idx` (0% padding, single static shape
   for zero-recompile `torch.compile` throughput).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mapperatorinator.placement.data import SONG_STEM_DIM
from mapperatorinator.placement.schema import (
    GLOBAL_COND_DIM,
    NUM_OBJ_TYPES,
    OBJ_COND_DIM,
    PLAYFIELD_H,
    PLAYFIELD_W,
    TARGET_DIM,
)
from mapperatorinator.placement.styles import MAPPER_VOCAB_SIZE, TAG_DIM


def ensure_triton_libcuda_env() -> None:
    """On NixOS (no /sbin/ldconfig), point Triton at /run/opengl-driver/lib so torch.compile works."""
    if os.environ.get("TRITON_LIBCUDA_PATH"):
        return
    if not Path("/sbin/ldconfig").exists() and Path("/run/opengl-driver/lib/libcuda.so.1").exists():
        os.environ["TRITON_LIBCUDA_PATH"] = "/run/opengl-driver/lib"


@dataclass
class PlacementDiTConfig:
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    target_dim: int = TARGET_DIM
    obj_cond_dim: int = OBJ_COND_DIM
    global_cond_dim: int = GLOBAL_COND_DIM
    audio_dim: int = 0  # 0 for audio-free, or SONG_STEM_DIM (260) for BS-RoFormer stems
    coord_freq_dim: int = 64  # Fourier dims per target coordinate channel (0 disables Fourier)
    coord_max_period: float = 10000.0
    mapper_vocab_size: int = MAPPER_VOCAB_SIZE  # 0 disables mapper style embedding
    tag_dim: int = TAG_DIM  # 0 disables community descriptor tag embedding
    rope_theta: float = 10000.0
    beat_rope_scale: float = 4.0  # 1/4 beat = 1.0 radian unit at highest frequency

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PlacementDiTConfig":
        defaults = {
            "coord_freq_dim": 0,
            "mapper_vocab_size": 0,
            "tag_dim": 0,
        }
        merged = {**defaults, **data}
        valid = {k: v for k, v in merged.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm * self.weight.float()).to(x.dtype)


class FourierCoordEmbed(nn.Module):
    """Multi-frequency sinusoidal coordinate encoder on pixel-scaled x_t (inspired by osu-diffusion FirstLayer)."""

    def __init__(self, target_dim: int, d_model: int, freq_dim: int = 64, max_period: float = 10000.0):
        super().__init__()
        if freq_dim % 2 != 0:
            raise ValueError(f"coord_freq_dim must be even, got {freq_dim}")
        self.target_dim = target_dim
        self.freq_dim = freq_dim
        half = freq_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / max(1, half)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        scales = [PLAYFIELD_W * 0.5, PLAYFIELD_H * 0.5] + [256.0] * max(0, target_dim - 2)
        self.register_buffer("coord_scales", torch.tensor(scales[:target_dim], dtype=torch.float32), persistent=False)
        in_dim = target_dim * (freq_dim + 1)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        x_px = x_t.float() * self.coord_scales
        args = x_px.unsqueeze(-1) * self.freqs
        fourier = torch.cat([args.cos(), args.sin()], dim=-1).flatten(-2)
        feat = torch.cat([x_t.float(), fourier], dim=-1).to(self.mlp[0].weight.dtype)
        return self.mlp(feat)


class DualRotaryEmbedding(nn.Module):
    """Applies Index-RoPE to the first half of head dims and Beat-Time RoPE to the second half."""

    def __init__(self, head_dim: int, theta: float = 10000.0, beat_scale: float = 4.0):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim must be divisible by 4 for dual RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.half = head_dim // 2
        self.beat_scale = float(beat_scale)
        inv_freq = 1.0 / (theta ** (torch.arange(0, self.half, 2, dtype=torch.float32) / self.half))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)

    def compute_cos_sin(
        self,
        beat_pos: torch.Tensor,
        *,
        pos_idx: torch.Tensor | None = None,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute rotary cos/sin tables ONCE per forward pass instead of once per layer."""
        bsz, seq_len = beat_pos.shape
        device = beat_pos.device

        if pos_idx is None:
            idx = torch.arange(seq_len, device=device, dtype=torch.float32)
            idx_freqs = torch.outer(idx, self.inv_freq)
            idx_cos = idx_freqs.cos()[None, None, :, :].to(dtype)
            idx_sin = idx_freqs.sin()[None, None, :, :].to(dtype)
        else:
            idx_freqs = pos_idx.float().unsqueeze(-1) * self.inv_freq[None, None, :]
            idx_cos = idx_freqs.cos().unsqueeze(1).to(dtype)
            idx_sin = idx_freqs.sin().unsqueeze(1).to(dtype)

        b_scaled = beat_pos.float() * self.beat_scale
        beat_freqs = b_scaled.unsqueeze(-1) * self.inv_freq[None, None, :]
        beat_cos = beat_freqs.cos().unsqueeze(1).to(dtype)
        beat_sin = beat_freqs.sin().unsqueeze(1).to(dtype)
        return idx_cos, idx_sin, beat_cos, beat_sin

    def apply(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx_cos, idx_sin, beat_cos, beat_sin = cos_sin
        q_idx, q_beat = q[..., : self.half], q[..., self.half :]
        k_idx, k_beat = k[..., : self.half], k[..., self.half :]
        q_rot = torch.cat(
            (self._apply_rotary(q_idx, idx_cos, idx_sin), self._apply_rotary(q_beat, beat_cos, beat_sin)),
            dim=-1,
        )
        k_rot = torch.cat(
            (self._apply_rotary(k_idx, idx_cos, idx_sin), self._apply_rotary(k_beat, beat_cos, beat_sin)),
            dim=-1,
        )
        return q_rot, k_rot


class SinusoidalTimestepEmbed(nn.Module):
    def __init__(self, d_model: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([args.cos(), args.sin()], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(d_model, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if shift.ndim == 2:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return x * (1.0 + scale) + shift


class DiTBlock(nn.Module):
    """Bidirectional Transformer block with Dual RoPE, QK-Norm, SwiGLU, and AdaLN-Zero."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=True)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = float(dropout)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(round((d_model * mlp_ratio * 2.0 / 3.0) / 64.0) * 64)
        self.mlp = SwiGLU(d_model, max(128, hidden), dropout=dropout)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model, bias=True),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        rope: DualRotaryEmbedding,
        *,
        attn_mask: torch.Tensor | None = None,
        block_mask=None,
        doc_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Compute AdaLN once per song (M rows), then gather by doc_id if packed -> negligible cost!
        ada = self.adaLN(c)
        if doc_id is not None:
            ada = ada[doc_id]  # (B_pack, T_pack, 6*D)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada.chunk(6, dim=-1)

        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        bsz, seq_len, dim = h.shape
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = rope.apply(q, k, cos_sin)

        if block_mask is not None:
            from torch.nn.attention.flex_attention import flex_attention

            attn_out = flex_attention(q, k, v, block_mask=block_mask)
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop if self.training else 0.0,
                is_causal=False,
            )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        g_msa = gate_msa.unsqueeze(1) if gate_msa.ndim == 2 else gate_msa
        x = x + g_msa * self.proj(attn_out)

        h2 = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        g_mlp = gate_mlp.unsqueeze(1) if gate_mlp.ndim == 2 else gate_mlp
        x = x + g_mlp * self.mlp(h2)
        return x


class PlacementDiT(nn.Module):
    """Full-Song Bidirectional 2D Placement Diffusion Transformer (Rectified Flow Matching)."""

    def __init__(self, cfg: PlacementDiTConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        if d % cfg.n_heads != 0:
            raise ValueError(f"d_model={d} must be divisible by n_heads={cfg.n_heads}")

        if cfg.coord_freq_dim > 0:
            self.x_embed = FourierCoordEmbed(
                cfg.target_dim, d, freq_dim=cfg.coord_freq_dim, max_period=cfg.coord_max_period
            )
        else:
            self.x_embed = nn.Linear(cfg.target_dim, d)

        self.obj_type_embed = nn.Embedding(NUM_OBJ_TYPES, d)
        self.obj_cond_mlp = nn.Sequential(
            nn.Linear(cfg.obj_cond_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        if cfg.audio_dim > 0:
            self.audio_norm = nn.LayerNorm(cfg.audio_dim)
            self.audio_proj = nn.Linear(cfg.audio_dim, d)
            nn.init.zeros_(self.audio_proj.weight)
            nn.init.zeros_(self.audio_proj.bias)
        else:
            self.audio_norm = None
            self.audio_proj = None

        self.t_embed = SinusoidalTimestepEmbed(d)
        self.global_mlp = nn.Sequential(
            nn.Linear(cfg.global_cond_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.null_global_emb = nn.Parameter(torch.zeros(d))

        if cfg.mapper_vocab_size > 0:
            self.mapper_embed = nn.Embedding(cfg.mapper_vocab_size, d)
            nn.init.normal_(self.mapper_embed.weight, std=0.02)
            with torch.no_grad():
                self.mapper_embed.weight[0].zero_()
        else:
            self.mapper_embed = None

        if cfg.tag_dim > 0:
            self.tag_mlp = nn.Sequential(
                nn.Linear(cfg.tag_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
            nn.init.zeros_(self.tag_mlp[2].weight)
            nn.init.zeros_(self.tag_mlp[2].bias)
            self.null_tag_emb = nn.Parameter(torch.zeros(d))
        else:
            self.tag_mlp = None
            self.null_tag_emb = None

        self.rope = DualRotaryEmbedding(d // cfg.n_heads, theta=cfg.rope_theta, beat_scale=cfg.beat_rope_scale)
        self.blocks = nn.ModuleList(
            [DiTBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.n_layers)]
        )

        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d, 2 * d, bias=True),
        )
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        self.final_proj = nn.Linear(d, cfg.target_dim, bias=True)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        obj_type: torch.Tensor,
        obj_cond: torch.Tensor,
        beat_pos: torch.Tensor,
        global_cond: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        audio_stems: torch.Tensor | None = None,
        mapper_id: torch.Tensor | None = None,
        tag_vec: torch.Tensor | None = None,
        cond_drop_mask: torch.Tensor | None = None,
        style_drop_mask: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        pos_idx: torch.Tensor | None = None,
        block_mask=None,
    ) -> torch.Tensor:
        """Predict Rectified Flow velocity v(x_t, t | rhythm, global_cond, style, audio_stems).

        In packed mode:
        - `x_t, obj_type, obj_cond, beat_pos, mask, audio_stems, doc_id, pos_idx` have batch dim `B_pack` (usually 1)
          and length `T_pack`.
        - `t, global_cond, mapper_id, tag_vec, cond_drop_mask, style_drop_mask` have length `M` (number of packed songs),
          indexed per token via `doc_id` (`0..M-1`).
        """
        h = self.x_embed(x_t) + self.obj_type_embed(obj_type) + self.obj_cond_mlp(obj_cond)

        if self.audio_proj is not None and audio_stems is not None:
            a = self.audio_proj(self.audio_norm(audio_stems))
            if cond_drop_mask is not None:
                if doc_id is not None:
                    keep = (~cond_drop_mask[doc_id]).to(a.dtype).unsqueeze(-1)
                else:
                    keep = (~cond_drop_mask).to(a.dtype)[:, None, None]
                a = a * keep
            h = h + a

        g_emb = self.global_mlp(global_cond)
        if cond_drop_mask is not None:
            null_g = self.null_global_emb.to(g_emb.dtype).unsqueeze(0).expand_as(g_emb)
            g_emb = torch.where(cond_drop_mask.unsqueeze(-1), null_g, g_emb)

        c = self.t_embed(t) + g_emb

        if self.mapper_embed is not None and mapper_id is not None:
            mid = mapper_id
            if style_drop_mask is not None:
                mid = torch.where(style_drop_mask, torch.zeros_like(mid), mid)
            c = c + self.mapper_embed(mid)

        if self.tag_mlp is not None:
            if tag_vec is not None:
                t_emb = self.tag_mlp(tag_vec.to(g_emb.dtype))
                has_tag = (tag_vec.abs().sum(dim=-1) > 1e-4)
                null_t = self.null_tag_emb.to(g_emb.dtype).unsqueeze(0).expand_as(t_emb)
                drop_t = ~has_tag
                if style_drop_mask is not None:
                    drop_t = drop_t | style_drop_mask
                t_emb = torch.where(drop_t.unsqueeze(-1), null_t, t_emb)
            else:
                t_emb = self.null_tag_emb.to(g_emb.dtype).unsqueeze(0).expand(g_emb.shape[0], -1)
            c = c + t_emb

        cos_sin = self.rope.compute_cos_sin(beat_pos, pos_idx=pos_idx, dtype=h.dtype)
        attn_mask = None
        if block_mask is None and mask is not None:
            attn_mask = mask[:, None, None, :]

        for blk in self.blocks:
            h = blk(h, c, cos_sin, self.rope, attn_mask=attn_mask, block_mask=block_mask, doc_id=doc_id)

        final_ada = self.final_adaLN(c)
        if doc_id is not None:
            final_ada = final_ada[doc_id]
        shift, scale = final_ada.chunk(2, dim=-1)
        out = self.final_proj(_modulate(self.final_norm(h), shift, scale))
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
