"""Mappu Model: Multi-Scale Full-Song Stereo Audio Encoder + Causal Outer Song Decoder + Causal Micro-Object Head."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import math
import sys
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from mappu.engine.schema import (
    ANGLE_VOCAB,
    CHORD_RATIO_VOCAB,
    CURSOR_STATE_DIM,
    C_ALONG_VOCAB,
    C_PERP_VOCAB,
    DELTA_VOCAB,
    DIST_VOCAB,
    LOOKAHEAD_OFFSETS,
    NUM_LOOKAHEAD,
    REPEAT_VOCAB,
    SLIDER_EXIT_VOCAB,
    SPAN_VOCAB,
    SV_VOCAB,
    TYPE_NC_VOCAB,
)
from mappu.placement.data import SONG_STEM_DIM
from mappu.placement.model import (
    DualRotaryEmbedding,
    RMSNorm,
    SwiGLU,
    _modulate,
)
from mappu.placement.schema import GLOBAL_COND_DIM
from mappu.placement.styles import MAPPER_VOCAB_SIZE, TAG_DIM
from mappu.rhythm.audio_spec import AUDIO_SPEC_DIM
from mappu.rhythm.data import SONG_TOPLINE_DIM
from mappu.rhythm.grid import GRID_COND_DIM, SLOTS_PER_BEAT
from mappu.rhythm.model import ConformerConvModule

try:
    if sys.platform != "win32" and importlib.util.find_spec("triton") is not None:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention as _raw_flex_attention
        _compiled_flex_attention = torch.compile(_raw_flex_attention)
        _HAS_FLEX = True
    else:
        _compiled_flex_attention = None
        _HAS_FLEX = False
except Exception:
    _compiled_flex_attention = None
    _HAS_FLEX = False


@dataclass
class MappuConfig:
    d_model: int = 512
    n_heads: int = 8
    enc_fine_layers: int = 4
    enc_coarse_layers: int = 4
    enc_window: int = 96           # ±96 slots = ±8 beats sliding window in fine encoder (O(T) memory)
    enc_conv_kernel: int = 7
    dec_layers: int = 12
    dec_mlp_ratio: float = 3.0
    d_inner: int = 384
    inner_layers: int = 3
    inner_heads: int = 6
    dropout: float = 0.05
    spec_dim: int = AUDIO_SPEC_DIM
    stems_dim: int = 0             # 0 during web pretrain; SONG_STEM_DIM (260) during RQL fine-tune
    topline_dim: int = 0           # 0 during web pretrain; SONG_TOPLINE_DIM (768) during RQL fine-tune
    grid_cond_dim: int = GRID_COND_DIM
    global_cond_dim: int = GLOBAL_COND_DIM
    mapper_vocab_size: int = MAPPER_VOCAB_SIZE
    tag_dim: int = TAG_DIM
    rope_theta: float = 10000.0
    beat_rope_scale: float = 4.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MappuConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class _Rotary1D(nn.Module):
    """Standard 1D RoPE supporting arbitrary continuous or integer positions."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pos: (B, L)
        freqs = pos.float().unsqueeze(-1) * self.inv_freq[None, None, :]
        return torch.cos(freqs), torch.sin(freqs)


def _apply_1d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D), cos/sin: (B, L, D/2)
    c = cos.unsqueeze(1).to(x.dtype)
    s = sin.unsqueeze(1).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class FineEncoderBlock(nn.Module):
    """Fine beat-grid Conformer block: dw-conv + sliding-window RoPE attention + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, conv_kernel: int, window: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = int(window)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm_conv = RMSNorm(d_model)
        self.conv = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, int(d_model * 2.5), dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mask: torch.Tensor,
        win_block_mask: Any | None = None,
        win_sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_1d_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = _apply_1d_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        if win_block_mask is not None:
            attn = _compiled_flex_attention(q, k, v, block_mask=win_block_mask)
        else:
            attn = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=win_sdpa_mask,
                dropout_p=self.drop.p if self.training else 0.0,
            )
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.proj(attn))
        mask_f = slot_mask.unsqueeze(-1).to(x.dtype)
        x = x + self.conv(self.norm_conv(x), mask_f=mask_f)
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x * mask_f


class CoarseBeatBlock(nn.Module):
    """Full-song global RoPE Transformer block over beat-level tokens (T // 12 ≈ 400..1000)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, int(d_model * 3.0), dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, M, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_1d_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = _apply_1d_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        # Key padding mask: (B, 1, 1, M)
        sdpa_mask = beat_mask[:, None, None, :]
        attn = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=sdpa_mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.drop(self.proj(attn))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x * beat_mask.unsqueeze(-1).to(x.dtype)


class MultiScaleAudioEncoder(nn.Module):
    """2-scale stereo audio + beat-grid encoder: Fine sliding-window Conformer + Coarse full-song Beat Transformer."""

    def __init__(self, cfg: MappuConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.in_proj = nn.Sequential(
            nn.Linear(cfg.spec_dim + cfg.grid_cond_dim, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        # Zero-init residual adapters for BS-RoFormer stems & MuScriptor topline (added in RQL fine-tune)
        if cfg.stems_dim > 0:
            self.stems_proj = nn.Sequential(RMSNorm(cfg.stems_dim), nn.Linear(cfg.stems_dim, D))
            self.stems_gate = nn.Parameter(torch.zeros(1))
        else:
            self.stems_proj = None
            self.stems_gate = None

        if cfg.topline_dim > 0:
            self.topline_proj = nn.Sequential(RMSNorm(cfg.topline_dim), nn.Linear(cfg.topline_dim, D))
            self.topline_gate = nn.Parameter(torch.zeros(1))
        else:
            self.topline_proj = None
            self.topline_gate = None

        self.fine_rope = _Rotary1D(D // cfg.n_heads, theta=cfg.rope_theta)
        self.coarse_rope = _Rotary1D(D // cfg.n_heads, theta=cfg.rope_theta)

        self.fine_pre = nn.ModuleList([
            FineEncoderBlock(D, cfg.n_heads, cfg.enc_conv_kernel, cfg.enc_window, cfg.dropout)
            for _ in range(max(1, cfg.enc_fine_layers // 2))
        ])
        self.pool_proj = nn.Linear(D * SLOTS_PER_BEAT, D)
        self.coarse_blocks = nn.ModuleList([
            CoarseBeatBlock(D, cfg.n_heads, cfg.dropout)
            for _ in range(cfg.enc_coarse_layers)
        ])
        self.upsample_proj = nn.Linear(D, D)
        self.upsample_gate = nn.Parameter(torch.full((1,), 0.2))
        self.fine_post = nn.ModuleList([
            FineEncoderBlock(D, cfg.n_heads, cfg.enc_conv_kernel, cfg.enc_window, cfg.dropout)
            for _ in range(cfg.enc_fine_layers - max(1, cfg.enc_fine_layers // 2))
        ])
        self.out_fine_norm = RMSNorm(D)
        self.out_beat_norm = RMSNorm(D)

    def _build_window_masks(self, slot_mask: torch.Tensor) -> tuple[Any | None, torch.Tensor | None]:
        B, T = slot_mask.shape
        W = self.cfg.enc_window
        use_flex = _HAS_FLEX and slot_mask.is_cuda and T >= 512
        if use_flex:
            valid = slot_mask

            def mask_mod(b, h, q_idx, kv_idx):
                in_win = (q_idx - kv_idx).abs() <= W
                return in_win & valid[b, kv_idx]

            bm = create_block_mask(mask_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=slot_mask.device)
            return bm, None

        idx = torch.arange(T, device=slot_mask.device)
        win = (idx[:, None] - idx[None, :]).abs() <= W  # (T, T)
        # Ensure padded queries still have at least diagonal True so softmax doesn't NaN
        key_valid = slot_mask[:, None, None, :]          # (B, 1, 1, T)
        sdpa_mask = win[None, None, :, :] & key_valid
        eye = torch.eye(T, dtype=torch.bool, device=slot_mask.device)[None, None, :, :]
        sdpa_mask = sdpa_mask | eye
        return None, sdpa_mask

    def forward(
        self,
        spec: torch.Tensor,
        grid_cond: torch.Tensor,
        beat_pos: torch.Tensor,
        slot_mask: torch.Tensor,
        *,
        stems: torch.Tensor | None = None,
        topline: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(h_fine [B, T, D], h_beat [B, T//12, D], beat_mask [B, T//12])``."""
        B, T, _ = spec.shape
        assert T % SLOTS_PER_BEAT == 0, f"T={T} must be a multiple of {SLOTS_PER_BEAT}"
        M = T // SLOTS_PER_BEAT

        x = self.in_proj(torch.cat([spec, grid_cond], dim=-1))
        if self.stems_proj is not None and stems is not None:
            x = x + self.stems_gate.tanh() * self.stems_proj(stems)
        if self.topline_proj is not None and topline is not None:
            x = x + self.topline_gate.tanh() * self.topline_proj(topline)
        x = x * slot_mask.unsqueeze(-1).to(x.dtype)

        fine_pos = torch.arange(T, device=x.device, dtype=torch.float32).unsqueeze(0).expand(B, T)
        f_cos, f_sin = self.fine_rope(fine_pos)
        win_bm, win_sdpa = self._build_window_masks(slot_mask)

        for blk in self.fine_pre:
            x = blk(x, f_cos, f_sin, slot_mask, win_block_mask=win_bm, win_sdpa_mask=win_sdpa)

        # Pool 12 slots -> 1 beat token for global full-song attention
        beat_mask = slot_mask.view(B, M, SLOTS_PER_BEAT).any(dim=-1)  # (B, M)
        h_beat = self.pool_proj(x.view(B, M, SLOTS_PER_BEAT * self.cfg.d_model))
        h_beat = h_beat * beat_mask.unsqueeze(-1).to(h_beat.dtype)

        beat_pos_coarse = beat_pos.view(B, M, SLOTS_PER_BEAT).mean(dim=-1)
        c_cos, c_sin = self.coarse_rope(beat_pos_coarse)
        for blk in self.coarse_blocks:
            h_beat = blk(h_beat, c_cos, c_sin, beat_mask)

        # Upsample full-song context back into fine slots
        up = self.upsample_proj(h_beat).unsqueeze(2).expand(B, M, SLOTS_PER_BEAT, self.cfg.d_model).reshape(B, T, -1)
        x = (x + self.upsample_gate.tanh() * up) * slot_mask.unsqueeze(-1).to(x.dtype)

        for blk in self.fine_post:
            x = blk(x, f_cos, f_sin, slot_mask, win_block_mask=win_bm, win_sdpa_mask=win_sdpa)

        return self.out_fine_norm(x), self.out_beat_norm(h_beat), beat_mask


class OuterDecoderBlock(nn.Module):
    """Causal Full-Song Decoder block: AdaLN-Zero + Dual-RoPE Self-Attn (KV-cached) + Coarse-Beat Cross-Attn + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm_x = RMSNorm(d_model)
        self.q_x = nn.Linear(d_model, d_model, bias=False)
        self.kv_x = nn.Linear(d_model, d_model * 2, bias=False)
        self.qx_norm = RMSNorm(self.head_dim)
        self.kx_norm = RMSNorm(self.head_dim)
        self.proj_x = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, int(d_model * mlp_ratio), dropout=dropout)
        self.drop = nn.Dropout(dropout)

        # AdaLN-Zero modulation (shift/scale/gate for self-attn, cross-attn, mlp = 9 chunks)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 9))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def precompute_cross_kv(self, h_beat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = h_beat.shape
        kv = self.kv_x(h_beat).view(B, M, 2, self.n_heads, self.head_dim)
        kx, vx = kv.unbind(dim=2)
        kx = self.kx_norm(kx).transpose(1, 2)
        vx = vx.transpose(1, 2)
        return kx, vx

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        rope: DualRotaryEmbedding,
        rope_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        h_beat: torch.Tensor | None,
        beat_mask: torch.Tensor,
        *,
        kv_cache: dict[str, torch.Tensor] | None = None,
        cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        sh1, sc1, g1, shx, scx, gx, sh2, sc2, g2 = self.ada(cond).chunk(9, dim=-1)

        # 1. Causal Self-Attention with Dual Index + Beat-Time RoPE
        h = _modulate(self.norm1(x), sh1, sc1)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        q, k = rope.apply(q, k, rope_tables)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"] = k
            kv_cache["v"] = v
            is_causal = L > 1
        else:
            is_causal = True

        attn = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=is_causal,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).contiguous().view(B, L, D)
        x = x + g1.unsqueeze(1) * self.drop(self.proj(attn))

        # 2. Cross-Attention to full-song coarse beat representations
        hx = _modulate(self.norm_x(x), shx, scx)
        qx = self.qx_norm(self.q_x(hx).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2)
        if cross_kv is not None:
            kx, vx = cross_kv
        else:
            assert h_beat is not None
            kx, vx = self.precompute_cross_kv(h_beat)
        x_attn = F.scaled_dot_product_attention(
            qx, kx, vx,
            attn_mask=beat_mask[:, None, None, :],
            dropout_p=self.drop.p if self.training else 0.0,
        )
        x_attn = x_attn.transpose(1, 2).contiguous().view(B, L, D)
        x = x + gx.unsqueeze(1) * self.drop(self.proj_x(x_attn))

        # 3. SwiGLU MLP
        hm = _modulate(self.norm2(x), sh2, sc2)
        x = x + g2.unsqueeze(1) * self.drop(self.mlp(hm))
        return x


class InnerDepthBlock(nn.Module):
    """Tiny causal Transformer block for the 10-step Micro-Object Head."""

    def __init__(self, d_inner: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads
        self.norm1 = RMSNorm(d_inner)
        self.qkv = nn.Linear(d_inner, d_inner * 3, bias=False)
        self.proj = nn.Linear(d_inner, d_inner, bias=False)
        self.norm2 = RMSNorm(d_inner)
        self.mlp = SwiGLU(d_inner, int(d_inner * 2.5), dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(N, S, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        attn = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).contiguous().view(N, S, D)
        x = x + self.drop(self.proj(attn))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class MicroObjectHead(nn.Module):
    """Causal 10-step Depth Transformer predicting one complete osu! hit object in physical order.

    Micro-step sequence:
      0: z_i                                    -> delta_tok (98)
      1: emb(delta) + cur_audio(H_enc[s_i])     -> type_nc (6)
      2: emb(type_nc)                           -> span_tok (49), repeat_tok (8)
      3: emb(span) + emb(repeat)                -> sv_tok (25)
      4: emb(sv)                                -> dist_tok (96), dist_res (1)
      5: emb(dist) + proj(dist_res)             -> angle_tok (72), angle_res (1)
      6: emb(angle) + proj(angle_res)           -> exit_ang_tok (72)
      7: emb(exit_ang)                          -> chord_ratio_tok (25), c1_along_tok (21)
      8: emb(chord_ratio) + emb(c1_along)       -> c1_perp_tok (33), c2_along_tok (21)
      9: emb(c1_perp) + emb(c2_along)           -> c2_perp_tok (33)
    """

    NUM_MICRO_STEPS = 10

    def __init__(self, d_model: int, d_inner: int, n_layers: int, n_heads: int, dropout: float):
        super().__init__()
        self.d_inner = d_inner
        self.z_proj = nn.Linear(d_model, d_inner)
        self.cur_audio_proj = nn.Linear(d_model, d_inner)
        self.pos_emb = nn.Parameter(torch.randn(1, self.NUM_MICRO_STEPS, d_inner) * 0.02)

        # Token embeddings for autoregressive micro-steps
        self.emb_delta = nn.Embedding(DELTA_VOCAB, d_inner)
        self.emb_type_nc = nn.Embedding(TYPE_NC_VOCAB, d_inner)
        self.emb_span = nn.Embedding(SPAN_VOCAB, d_inner)
        self.emb_repeat = nn.Embedding(REPEAT_VOCAB, d_inner)
        self.emb_sv = nn.Embedding(SV_VOCAB, d_inner)
        self.emb_dist = nn.Embedding(DIST_VOCAB, d_inner)
        self.emb_angle = nn.Embedding(ANGLE_VOCAB, d_inner)
        self.emb_exit_ang = nn.Embedding(SLIDER_EXIT_VOCAB, d_inner)
        self.emb_chord_ratio = nn.Embedding(CHORD_RATIO_VOCAB, d_inner)
        self.emb_c1_along = nn.Embedding(C_ALONG_VOCAB, d_inner)
        self.emb_c1_perp = nn.Embedding(C_PERP_VOCAB, d_inner)
        self.emb_c2_along = nn.Embedding(C_ALONG_VOCAB, d_inner)
        self.proj_dist_res = nn.Linear(1, d_inner)
        self.proj_angle_res = nn.Linear(1, d_inner)

        self.blocks = nn.ModuleList([
            InnerDepthBlock(d_inner, n_heads, dropout)
            for _ in range(n_layers)
        ])
        self.out_norm = RMSNorm(d_inner)

        # Output prediction heads
        self.head_delta = nn.Linear(d_inner, DELTA_VOCAB)
        self.head_type_nc = nn.Linear(d_inner, TYPE_NC_VOCAB)
        self.head_span = nn.Linear(d_inner, SPAN_VOCAB)
        self.head_repeat = nn.Linear(d_inner, REPEAT_VOCAB)
        self.head_sv = nn.Linear(d_inner, SV_VOCAB)
        self.head_dist = nn.Linear(d_inner, DIST_VOCAB)
        self.head_dist_res = nn.Linear(d_inner, 1)
        self.head_angle = nn.Linear(d_inner, ANGLE_VOCAB)
        self.head_angle_res = nn.Linear(d_inner, 1)
        self.head_exit_ang = nn.Linear(d_inner, SLIDER_EXIT_VOCAB)
        self.head_chord_ratio = nn.Linear(d_inner, CHORD_RATIO_VOCAB)
        self.head_c1_along = nn.Linear(d_inner, C_ALONG_VOCAB)
        self.head_c1_perp = nn.Linear(d_inner, C_PERP_VOCAB)
        self.head_c2_along = nn.Linear(d_inner, C_ALONG_VOCAB)
        self.head_c2_perp = nn.Linear(d_inner, C_PERP_VOCAB)

    def run_prefix(self, seq: torch.Tensor) -> torch.Tensor:
        """Run depth transformer over micro-step prefix `seq` of shape `(N, S, d_inner)` (`1 <= S <= 10`)."""
        S = seq.shape[1]
        h = seq + self.pos_emb[:, :S, :]
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)

    def forward_teacher_forced(
        self,
        z: torch.Tensor,
        cur_audio: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Parallel teacher-forced forward across all `(B, L)` objects -> dict of logits `(B, L, V)`."""
        B, L, _ = z.shape
        N = B * L
        zf = z.reshape(N, -1)
        af = cur_audio.reshape(N, -1)

        s0 = self.z_proj(zf)
        s1 = self.emb_delta(batch["delta_tok"].reshape(N)) + self.cur_audio_proj(af)
        s2 = self.emb_type_nc(batch["type_nc"].reshape(N))
        s3 = self.emb_span(batch["span_tok"].reshape(N)) + self.emb_repeat(batch["repeat_tok"].reshape(N))
        s4 = self.emb_sv(batch["sv_tok"].reshape(N))
        s5 = self.emb_dist(batch["dist_tok"].reshape(N)) + self.proj_dist_res(batch["dist_res"].reshape(N, 1).to(zf.dtype))
        s6 = self.emb_angle(batch["angle_tok"].reshape(N)) + self.proj_angle_res(batch["angle_res"].reshape(N, 1).to(zf.dtype))
        s7 = self.emb_exit_ang(batch["exit_ang_tok"].reshape(N))
        s8 = self.emb_chord_ratio(batch["chord_ratio_tok"].reshape(N)) + self.emb_c1_along(batch["c1_along_tok"].reshape(N))
        s9 = self.emb_c1_perp(batch["c1_perp_tok"].reshape(N)) + self.emb_c2_along(batch["c2_along_tok"].reshape(N))

        seq = torch.stack([s0, s1, s2, s3, s4, s5, s6, s7, s8, s9], dim=1)  # (N, 10, d_inner)
        h = self.run_prefix(seq).view(B, L, self.NUM_MICRO_STEPS, self.d_inner)

        return {
            "delta": self.head_delta(h[:, :, 0]),
            "type_nc": self.head_type_nc(h[:, :, 1]),
            "span": self.head_span(h[:, :, 2]),
            "repeat": self.head_repeat(h[:, :, 2]),
            "sv": self.head_sv(h[:, :, 3]),
            "dist": self.head_dist(h[:, :, 4]),
            "dist_res": 0.5 * torch.tanh(self.head_dist_res(h[:, :, 4]).squeeze(-1)),
            "angle": self.head_angle(h[:, :, 5]),
            "angle_res": 0.5 * torch.tanh(self.head_angle_res(h[:, :, 5]).squeeze(-1)),
            "exit_ang": self.head_exit_ang(h[:, :, 6]),
            "chord_ratio": self.head_chord_ratio(h[:, :, 7]),
            "c1_along": self.head_c1_along(h[:, :, 7]),
            "c1_perp": self.head_c1_perp(h[:, :, 8]),
            "c2_along": self.head_c2_along(h[:, :, 8]),
            "c2_perp": self.head_c2_perp(h[:, :, 9]),
        }


class MappuModel(nn.Module):
    """Full-Song Autoregressive Beat-Grid + Polar-Flow Transformer (~81M params)."""

    def __init__(self, cfg: MappuConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        self.encoder = MultiScaleAudioEncoder(cfg)

        # Global conditioning (SR, Aim, Speed, CS, AR, OD, HP, SM, Year + Mapper + Tags)
        self.global_mlp = nn.Sequential(
            nn.Linear(cfg.global_cond_dim, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.null_global = nn.Parameter(torch.zeros(1, D))
        self.mapper_emb = nn.Embedding(cfg.mapper_vocab_size + 1, D)
        self.tag_proj = nn.Sequential(nn.Linear(cfg.tag_dim, D), nn.SiLU(), nn.Linear(D, D))
        self.cond_norm = RMSNorm(D)

        # Previous-object summary embedding fed into Outer Decoder step i
        self.bos_obj_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.prev_delta_emb = nn.Embedding(DELTA_VOCAB, D)
        self.prev_type_emb = nn.Embedding(TYPE_NC_VOCAB, D)
        self.prev_span_emb = nn.Embedding(SPAN_VOCAB, D)
        self.prev_rep_emb = nn.Embedding(REPEAT_VOCAB, D)
        self.prev_sv_emb = nn.Embedding(SV_VOCAB, D)
        self.prev_dist_emb = nn.Embedding(DIST_VOCAB, D)
        self.prev_ang_emb = nn.Embedding(ANGLE_VOCAB, D)
        self.prev_exit_emb = nn.Embedding(SLIDER_EXIT_VOCAB, D)
        self.prev_cr_emb = nn.Embedding(CHORD_RATIO_VOCAB, D)
        self.prev_c1p_emb = nn.Embedding(C_PERP_VOCAB, D)
        self.prev_c2p_emb = nn.Embedding(C_PERP_VOCAB, D)

        # Explicit physical cursor state + 14-offset local musical lookahead strip
        self.cursor_proj = nn.Sequential(
            nn.Linear(CURSOR_STATE_DIM, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        # Compress each of the 14 lookahead slots D -> 64, then concat -> 14*64 -> D
        self.lookahead_down = nn.Linear(D, 64, bias=False)
        self.lookahead_proj = nn.Sequential(
            nn.Linear(NUM_LOOKAHEAD * 64, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.register_buffer(
            "lookahead_offsets",
            torch.tensor(LOOKAHEAD_OFFSETS, dtype=torch.long),
            persistent=False,
        )

        self.dec_in_norm = RMSNorm(D)
        self.dec_rope = DualRotaryEmbedding(
            D // cfg.n_heads,
            theta=cfg.rope_theta,
            beat_scale=cfg.beat_rope_scale,
        )
        self.dec_blocks = nn.ModuleList([
            OuterDecoderBlock(D, cfg.n_heads, cfg.dec_mlp_ratio, cfg.dropout)
            for _ in range(cfg.dec_layers)
        ])
        self.dec_out_norm = RMSNorm(D)

        self.micro_head = MicroObjectHead(
            D, cfg.d_inner, cfg.inner_layers, cfg.inner_heads, cfg.dropout
        )

    def build_cond(
        self,
        global_cond: torch.Tensor,
        mapper_id: torch.Tensor | None = None,
        tag_vec: torch.Tensor | None = None,
        *,
        cond_drop_mask: torch.Tensor | None = None,
        style_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = global_cond.shape[0]
        g = self.global_mlp(global_cond)
        if cond_drop_mask is not None:
            g = torch.where(cond_drop_mask[:, None], self.null_global.expand(B, -1), g)

        if mapper_id is None:
            m_idx = torch.zeros(B, dtype=torch.long, device=global_cond.device)
        else:
            m_idx = mapper_id.clamp(0, self.cfg.mapper_vocab_size)
        if style_drop_mask is not None:
            m_idx = torch.where(style_drop_mask, torch.zeros_like(m_idx), m_idx)
        m_emb = self.mapper_emb(m_idx)

        if tag_vec is None:
            t_emb = torch.zeros_like(g)
        else:
            tv = tag_vec
            if style_drop_mask is not None:
                tv = torch.where(style_drop_mask[:, None], torch.zeros_like(tv), tv)
            t_emb = self.tag_proj(tv)

        return self.cond_norm(g + m_emb + t_emb)

    def embed_object_summary(
        self,
        delta_tok: torch.Tensor,
        type_nc: torch.Tensor,
        span_tok: torch.Tensor,
        repeat_tok: torch.Tensor,
        sv_tok: torch.Tensor,
        dist_tok: torch.Tensor,
        angle_tok: torch.Tensor,
        exit_ang_tok: torch.Tensor,
        chord_ratio_tok: torch.Tensor,
        c1_perp_tok: torch.Tensor,
        c2_perp_tok: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.prev_delta_emb(delta_tok)
            + self.prev_type_emb(type_nc)
            + self.prev_span_emb(span_tok)
            + self.prev_rep_emb(repeat_tok)
            + self.prev_sv_emb(sv_tok)
            + self.prev_dist_emb(dist_tok)
            + self.prev_ang_emb(angle_tok)
            + self.prev_exit_emb(exit_ang_tok)
            + self.prev_cr_emb(chord_ratio_tok)
            + self.prev_c1p_emb(c1_perp_tok)
            + self.prev_c2p_emb(c2_perp_tok)
        )

    def gather_lookahead(self, h_fine_down: torch.Tensor, prev_end_slot: torch.Tensor) -> torch.Tensor:
        """Gather 14 musical lookahead slots around `prev_end_slot (B, L)` from `h_fine_down (B, T, 64)`."""
        B, T, C = h_fine_down.shape
        L = prev_end_slot.shape[1]
        idx = (prev_end_slot.unsqueeze(-1) + self.lookahead_offsets[None, None, :]).clamp(0, T - 1)  # (B, L, 14)
        flat_idx = idx.reshape(B, L * NUM_LOOKAHEAD).unsqueeze(-1).expand(B, L * NUM_LOOKAHEAD, C)
        gathered = torch.gather(h_fine_down, 1, flat_idx).reshape(B, L, NUM_LOOKAHEAD * C)
        return self.lookahead_proj(gathered)

    def gather_cur_audio(self, h_fine: torch.Tensor, cur_start_slot: torch.Tensor) -> torch.Tensor:
        B, T, D = h_fine.shape
        idx = cur_start_slot.clamp(0, T - 1).unsqueeze(-1).expand(B, cur_start_slot.shape[1], D)
        return torch.gather(h_fine, 1, idx)

    def encode_song(
        self,
        spec: torch.Tensor,
        grid_cond: torch.Tensor,
        beat_pos: torch.Tensor,
        slot_mask: torch.Tensor,
        *,
        stems: torch.Tensor | None = None,
        topline: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Encode full-song stereo audio once and precompute lookahead & decoder cross-attention KVs."""
        h_fine, h_beat, beat_mask = self.encoder(
            spec, grid_cond, beat_pos, slot_mask, stems=stems, topline=topline
        )
        h_fine_down = self.lookahead_down(h_fine)
        cross_kvs = [blk.precompute_cross_kv(h_beat) for blk in self.dec_blocks]
        return {
            "h_fine": h_fine,
            "h_fine_down": h_fine_down,
            "h_beat": h_beat,
            "beat_mask": beat_mask,
            "cross_kvs": cross_kvs,
        }

    def decode_step(
        self,
        *,
        step_idx: int,
        prev_obj_emb: torch.Tensor,
        cursor_state: torch.Tensor,
        prev_end_slot: torch.Tensor,
        step_beat_pos: torch.Tensor,
        cond: torch.Tensor,
        enc_cache: dict[str, Any],
        kv_caches: list[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Run one KV-cached outer decoder step for `(B, 1)` -> outer state `z_i (B, D)`."""
        B = cursor_state.shape[0]
        la = self.gather_lookahead(enc_cache["h_fine_down"], prev_end_slot.view(B, 1))
        x = self.dec_in_norm(prev_obj_emb.view(B, 1, -1) + self.cursor_proj(cursor_state.view(B, 1, -1)) + la)

        pos_idx = torch.full((B, 1), step_idx, dtype=torch.float32, device=x.device)
        rope_tables = self.dec_rope.compute_cos_sin(step_beat_pos.view(B, 1), pos_idx=pos_idx, dtype=x.dtype)

        for layer_i, blk in enumerate(self.dec_blocks):
            x = blk(
                x,
                cond,
                self.dec_rope,
                rope_tables,
                None,
                enc_cache["beat_mask"],
                kv_cache=kv_caches[layer_i],
                cross_kv=enc_cache["cross_kvs"][layer_i],
            )
        return self.dec_out_norm(x).squeeze(1)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        cond_drop_prob: float = 0.0,
        style_drop_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Full parallel teacher-forced forward pass returning logits for all micro-object heads."""
        B, L = batch["delta_tok"].shape
        device = batch["spec"].device

        h_fine, h_beat, beat_mask = self.encoder(
            batch["spec"],
            batch["grid_cond"],
            batch["beat_pos"],
            batch["slot_mask"],
            stems=batch.get("stems"),
            topline=batch.get("topline"),
        )
        h_fine_down = self.lookahead_down(h_fine)

        cond_drop = (
            (torch.rand(B, device=device) < cond_drop_prob)
            if (self.training and cond_drop_prob > 0.0)
            else None
        )
        style_drop = (
            (torch.rand(B, device=device) < style_drop_prob)
            if (self.training and style_drop_prob > 0.0)
            else None
        )
        if cond_drop is not None and style_drop is not None:
            style_drop = style_drop | cond_drop
        elif cond_drop is not None:
            style_drop = cond_drop

        cond = self.build_cond(
            batch["global_cond"],
            batch.get("mapper_id"),
            batch.get("tag_vec"),
            cond_drop_mask=cond_drop,
            style_drop_mask=style_drop,
        )

        # Shifted previous-object embeddings: step 0 gets BOS, step i gets summary of step i-1
        all_obj_emb = self.embed_object_summary(
            batch["delta_tok"],
            batch["type_nc"],
            batch["span_tok"],
            batch["repeat_tok"],
            batch["sv_tok"],
            batch["dist_tok"],
            batch["angle_tok"],
            batch["exit_ang_tok"],
            batch["chord_ratio_tok"],
            batch["c1_perp_tok"],
            batch["c2_perp_tok"],
        )
        bos = self.bos_obj_emb.expand(B, 1, -1).to(all_obj_emb.dtype)
        prev_obj_emb = torch.cat([bos, all_obj_emb[:, :-1, :]], dim=1) if L > 1 else bos

        la = self.gather_lookahead(h_fine_down, batch["prev_end_slot"])
        x = self.dec_in_norm(prev_obj_emb + self.cursor_proj(batch["cursor_state"]) + la)

        pos_idx = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0).expand(B, L)
        rope_tables = self.dec_rope.compute_cos_sin(batch["step_beat_pos"], pos_idx=pos_idx, dtype=x.dtype)

        for blk in self.dec_blocks:
            x = blk(x, cond, self.dec_rope, rope_tables, h_beat, beat_mask)
        z = self.dec_out_norm(x)

        cur_audio = self.gather_cur_audio(h_fine, batch["cur_start_slot"])
        return self.micro_head.forward_teacher_forced(z, cur_audio, batch)


def compute_mappu_loss(
    preds: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact factorized chain-rule Negative Log-Likelihood + smooth Huber sub-bin residual loss."""
    step_mask = batch["step_mask"]
    is_obj = batch["is_obj"] & step_mask
    is_placed = batch["is_placed"] & step_mask
    is_moving = batch["is_moving"] & step_mask
    is_slider = batch["is_slider"] & step_mask
    is_dur = (batch["is_slider"] | batch["is_spinner"]) & step_mask

    def _masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        V = logits.shape[-1]
        loss_raw = F.cross_entropy(
            logits.reshape(-1, V),
            target.reshape(-1),
            reduction="none",
            label_smoothing=float(label_smoothing),
        ).view_as(target)
        m = mask.to(loss_raw.dtype)
        denom = m.sum().clamp_min(1.0)
        return (loss_raw * m).sum() / denom

    def _masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss_raw = F.smooth_l1_loss(pred, target, beta=0.1, reduction="none")
        m = mask.to(loss_raw.dtype)
        return (loss_raw * m).sum() / m.sum().clamp_min(1.0)

    l_delta = _masked_ce(preds["delta"], batch["delta_tok"], step_mask)
    l_type = _masked_ce(preds["type_nc"], batch["type_nc"], is_obj)
    l_span = _masked_ce(preds["span"], batch["span_tok"], is_dur)
    l_rep = _masked_ce(preds["repeat"], batch["repeat_tok"], is_slider)
    l_sv = _masked_ce(preds["sv"], batch["sv_tok"], is_slider)
    l_dist = _masked_ce(preds["dist"], batch["dist_tok"], is_placed)
    l_ang = _masked_ce(preds["angle"], batch["angle_tok"], is_moving)
    l_exit = _masked_ce(preds["exit_ang"], batch["exit_ang_tok"], is_slider)
    l_cr = _masked_ce(preds["chord_ratio"], batch["chord_ratio_tok"], is_slider)
    l_c1a = _masked_ce(preds["c1_along"], batch["c1_along_tok"], is_slider)
    l_c1p = _masked_ce(preds["c1_perp"], batch["c1_perp_tok"], is_slider)
    l_c2a = _masked_ce(preds["c2_along"], batch["c2_along_tok"], is_slider)
    l_c2p = _masked_ce(preds["c2_perp"], batch["c2_perp_tok"], is_slider)

    l_dres = _masked_huber(preds["dist_res"], batch["dist_res"], is_moving)
    l_ares = _masked_huber(preds["angle_res"], batch["angle_res"], is_moving)

    # Balanced NLL: rhythm (delta+type) + polar placement (dist+angle) + slider geometry
    l_rhythm = l_delta + l_type + 0.5 * l_span + 0.25 * l_rep + 0.25 * l_sv
    l_polar = l_dist + l_ang + 0.35 * (l_dres + l_ares)
    l_curve = 0.5 * l_exit + 0.25 * (l_cr + l_c1a + l_c1p + l_c2a + l_c2p)
    total = l_rhythm + l_polar + l_curve

    stats = {
        "loss": float(total.detach().item()),
        "delta": float(l_delta.detach().item()),
        "type": float(l_type.detach().item()),
        "dist": float(l_dist.detach().item()),
        "angle": float(l_ang.detach().item()),
        "curve": float(l_curve.detach().item()),
    }
    return total, stats
