"""Full-Song Beat-Grid Rhythm Conformer for Stage 1 (Masked Discrete Diffusion / Exact NLL).

Combines:
- Macaron-style Conformer blocks (0.5x SwiGLU -> Bidirectional Dual-RoPE Attention with flex_attention/SDPA
  -> Depthwise Conv1d k=15 for razor-sharp ±7/12-beat local transient phrasing -> 0.5x SwiGLU)
- Per-song AdaLN-Zero conditioning on mask ratio, target SR / Aim / Speed / CS / AR / OD / SV / Year,
  Mapper ID, and 79 osu!std community tags (supports Positive + Negative Style CFG).
- Stereo BS-RoFormer `song_stems` (260d) + optional zero-init MuScriptor `song_topline` (768d) residual adapter.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from mapperatorinator.placement.data import SONG_STEM_DIM
from mapperatorinator.placement.model import (
    DualRotaryEmbedding,
    RMSNorm,
    SinusoidalTimestepEmbed,
    SwiGLU,
    _modulate,
)
from mapperatorinator.placement.schema import GLOBAL_COND_DIM
from mapperatorinator.placement.styles import MAPPER_VOCAB_SIZE, TAG_DIM
from mapperatorinator.rhythm.data import SONG_TOPLINE_DIM
from mapperatorinator.rhythm.grid import (
    GRID_COND_DIM,
    NUM_RHYTHM_CLASSES,
    RHYTHM_VOCAB_SIZE,
    SLOTS_PER_BEAT,
)


@dataclass
class RhythmConformerConfig:
    d_model: int = 384
    n_layers: int = 10
    n_heads: int = 6
    mlp_ratio: float = 4.0
    conv_kernel: int = 15  # Odd kernel; radius 7 < _CONV_SEP_GAP (8) so packed songs never bleed!
    dropout: float = 0.05
    grid_cond_dim: int = GRID_COND_DIM
    global_cond_dim: int = GLOBAL_COND_DIM
    spec_dim: int = 0               # 0 or AUDIO_SPEC_DIM (128) fast stereo HPSS-Mel + Onset Flux
    stems_dim: int = SONG_STEM_DIM  # 260 (zero-init residual adapter when spec_dim > 0)
    topline_dim: int = 0            # 0 or SONG_TOPLINE_DIM (768)
    mapper_vocab_size: int = MAPPER_VOCAB_SIZE
    tag_dim: int = TAG_DIM
    rope_theta: float = 10000.0
    beat_rope_scale: float = 4.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RhythmConformerConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class ConformerConvModule(nn.Module):
    """Depthwise separable Conformer convolution module with GLU gating."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.0):
        super().__init__()
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.norm = RMSNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask_f: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, T, D)
        if mask_f is not None:
            x = x * mask_f
        a, b = self.pw1(x).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)
        if mask_f is not None:
            h = h * mask_f
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.norm(h))
        h = self.drop(self.pw2(h))
        if mask_f is not None:
            h = h * mask_f
        return h


class RhythmConformerBlock(nn.Module):
    """Full-song Conformer block with AdaLN-Zero, Dual-RoPE Attention, and Depthwise Conv."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float, conv_kernel: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        hidden = max(128, int(round((d_model * mlp_ratio * 2.0 / 3.0) / 64.0) * 64))

        self.norm_ff1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ff1 = SwiGLU(d_model, hidden, dropout=dropout)

        self.norm_attn = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=True)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = float(dropout)

        self.norm_conv = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.conv = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.norm_ff2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ff2 = SwiGLU(d_model, hidden, dropout=dropout)

        # 9 AdaLN params: (shift, scale, gate) for [attn, conv, ff_pair]
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model, bias=True),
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
        mask_f: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ada = self.adaLN(c)
        if doc_id is not None:
            ada = ada[doc_id]
        s_a, sc_a, g_a, s_c, sc_c, g_c, s_f, sc_f, g_f = ada.chunk(9, dim=-1)

        def _gate(g: torch.Tensor) -> torch.Tensor:
            return g.unsqueeze(1) if g.ndim == 2 else g

        # 1. Half-step FFN 1
        x = x + 0.5 * _gate(g_f) * self.ff1(_modulate(self.norm_ff1(x), s_f, sc_f))

        # 2. Bidirectional Dual-RoPE Self-Attention
        h = _modulate(self.norm_attn(x), s_a, sc_a)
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
        x = x + _gate(g_a) * self.proj(attn_out)

        # 3. Local Depthwise Conv (k=15 -> ±7/12 beat transient context)
        hc = _modulate(self.norm_conv(x), s_c, sc_c)
        x = x + _gate(g_c) * self.conv(hc, mask_f=mask_f)

        # 4. Half-step FFN 2
        x = x + 0.5 * _gate(g_f) * self.ff2(_modulate(self.norm_ff2(x), s_f, sc_f))
        return x


class RhythmConformer(nn.Module):
    """Full-Song Beat-Grid Rhythm Conformer trained with Masked Discrete Diffusion NLL."""

    def __init__(self, cfg: RhythmConformerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        if d % cfg.n_heads != 0:
            raise ValueError(f"d_model={d} must be divisible by n_heads={cfg.n_heads}")

        self.tok_embed = nn.Embedding(RHYTHM_VOCAB_SIZE, d)
        self.subdiv_embed = nn.Embedding(SLOTS_PER_BEAT, d)
        self.grid_cond_mlp = nn.Sequential(
            nn.Linear(cfg.grid_cond_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        if cfg.spec_dim > 0:
            self.spec_norm = nn.LayerNorm(cfg.spec_dim)
            self.spec_proj = nn.Sequential(
                nn.Linear(cfg.spec_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
        else:
            self.spec_norm = None
            self.spec_proj = None

        if cfg.stems_dim > 0:
            self.stems_norm = nn.LayerNorm(cfg.stems_dim)
            self.stems_proj = nn.Sequential(
                nn.Linear(cfg.stems_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
            if cfg.spec_dim > 0:
                # Zero-init residual adapter so fine-tuning from spec-pretrained checkpoints starts identically
                nn.init.zeros_(self.stems_proj[2].weight)
                nn.init.zeros_(self.stems_proj[2].bias)
        else:
            self.stems_norm = None
            self.stems_proj = None

        if cfg.topline_dim > 0:
            self.topline_norm = nn.LayerNorm(cfg.topline_dim)
            self.topline_proj = nn.Linear(cfg.topline_dim, d)
            nn.init.zeros_(self.topline_proj.weight)
            nn.init.zeros_(self.topline_proj.bias)
        else:
            self.topline_norm = None
            self.topline_proj = None

        self.mask_ratio_embed = SinusoidalTimestepEmbed(d)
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
            [
                RhythmConformerBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.conv_kernel, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d, 2 * d, bias=True),
        )
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)

        self.rhythm_head = nn.Linear(d, NUM_RHYTHM_CLASSES)
        self.nc_head = nn.Linear(d, 1)
        self.sv_head = nn.Linear(d, 1)

    def forward(
        self,
        masked_tokens: torch.Tensor,
        mask_ratio: torch.Tensor,
        subdiv: torch.Tensor,
        grid_cond: torch.Tensor,
        beat_pos: torch.Tensor,
        global_cond: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        audio_spec: torch.Tensor | None = None,
        audio_stems: torch.Tensor | None = None,
        audio_topline: torch.Tensor | None = None,
        mapper_id: torch.Tensor | None = None,
        tag_vec: torch.Tensor | None = None,
        cond_drop_mask: torch.Tensor | None = None,
        style_drop_mask: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        pos_idx: torch.Tensor | None = None,
        block_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(rhythm_logits [B, T, 7], nc_logits [B, T], sv_log_pred [B, T])`."""
        h = self.tok_embed(masked_tokens) + self.subdiv_embed(subdiv) + self.grid_cond_mlp(grid_cond)

        if self.spec_proj is not None and audio_spec is not None:
            h = h + self.spec_proj(self.spec_norm(audio_spec.to(h.dtype)))

        if self.stems_proj is not None and audio_stems is not None:
            h = h + self.stems_proj(self.stems_norm(audio_stems.to(h.dtype)))

        if self.topline_proj is not None and audio_topline is not None:
            h = h + self.topline_proj(self.topline_norm(audio_topline.to(h.dtype)))

        g_emb = self.global_mlp(global_cond)
        if cond_drop_mask is not None:
            null_g = self.null_global_emb.to(g_emb.dtype).unsqueeze(0).expand_as(g_emb)
            g_emb = torch.where(cond_drop_mask.unsqueeze(-1), null_g, g_emb)

        c = self.mask_ratio_embed(mask_ratio) + g_emb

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
        mask_f = mask.unsqueeze(-1).to(h.dtype) if mask is not None else None

        for blk in self.blocks:
            h = blk(
                h, c, cos_sin, self.rope,
                attn_mask=attn_mask, block_mask=block_mask, doc_id=doc_id, mask_f=mask_f,
            )

        final_ada = self.final_adaLN(c)
        if doc_id is not None:
            final_ada = final_ada[doc_id]
        shift, scale = final_ada.chunk(2, dim=-1)
        h_out = _modulate(self.final_norm(h), shift, scale)

        rhythm_logits = self.rhythm_head(h_out)
        nc_logits = self.nc_head(h_out).squeeze(-1)
        sv_pred = self.sv_head(h_out).squeeze(-1)
        return rhythm_logits, nc_logits, sv_pred

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
