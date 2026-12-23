"""Exact NLL (Cross-Entropy) Masked Discrete Diffusion loss for Stage 1 Rhythm Conformer."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from mapperatorinator.rhythm.grid import (
    NUM_RHYTHM_CLASSES,
    TOK_CIRCLE,
    TOK_EMPTY,
    TOK_MASK,
    TOK_SLIDER_HEAD,
    TOK_SPINNER,
)


@dataclass
class RhythmLossWeights:
    nc_weight: float = 0.25
    sv_weight: float = 0.20
    full_mask_prob: float = 0.15    # Supervise pure 100%-masked start of generation directly
    span_mask_prob: float = 0.25    # Contiguous bar-span masking teaches verse/chorus infilling
    cfg_drop_prob: float = 0.15
    style_drop_prob: float = 0.25


def _sample_masks(
    tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    doc_id: torch.Tensor | None,
    n_songs: int,
    *,
    full_mask_prob: float = 0.15,
    span_mask_prob: float = 0.25,
    deterministic_p: float | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(masked_tokens, is_masked, p_mask_per_song)` for MDLM exact NLL training."""
    bsz, seq_len = tokens.shape
    device = tokens.device

    if deterministic_p is not None:
        p_song = torch.full((n_songs,), float(deterministic_p), device=device, dtype=torch.float32)
    else:
        p_song = torch.empty((n_songs,), device=device, dtype=torch.float32).uniform_(0.05, 1.0, generator=generator)
        if full_mask_prob > 0.0:
            full_flags = torch.rand((n_songs,), device=device, generator=generator) < float(full_mask_prob)
            p_song = torch.where(full_flags, torch.ones_like(p_song), p_song)

    p_tok = p_song[doc_id] if doc_id is not None else p_song[:, None].expand(bsz, seq_len)
    u = torch.rand((bsz, seq_len), device=device, generator=generator)
    is_masked = (u < p_tok) & valid_mask

    # Optional structured bar-span masking (contiguous 48..192 slot spans = 1..4 bars)
    if deterministic_p is None and span_mask_prob > 0.0 and seq_len >= 64:
        if float(torch.rand((), device=device, generator=generator).item()) < span_mask_prob:
            span_len = int(torch.randint(48, min(193, seq_len), (1,), device=device, generator=generator).item())
            start = int(torch.randint(0, max(1, seq_len - span_len), (1,), device=device, generator=generator).item())
            span_m = torch.zeros_like(is_masked)
            span_m[:, start : start + span_len] = True
            is_masked = (is_masked | span_m) & valid_mask

    masked_tokens = torch.where(is_masked, torch.full_like(tokens, TOK_MASK), tokens)
    return masked_tokens, is_masked, p_song


def compute_rhythm_loss(
    model,
    batch: dict[str, torch.Tensor],
    weights: RhythmLossWeights = RhythmLossWeights(),
    *,
    deterministic_p: float | None = None,
    generator: torch.Generator | None = None,
    disable_cfg_drop: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact Masked Discrete Diffusion NLL (Cross-Entropy) + new_combo BCE + SV loss."""
    tokens = batch["tokens"]          # (B, T) long in 0..6
    valid_mask = batch["mask"]        # (B, T) bool
    doc_id = batch.get("doc_id")      # (1, T) or None
    pos_idx = batch.get("pos_idx")
    block_mask = batch.get("block_mask")

    bsz = tokens.shape[0]
    device = tokens.device
    n_songs = int(batch["global_cond"].shape[0]) if doc_id is not None else bsz

    masked_tokens, is_masked, p_song = _sample_masks(
        tokens,
        valid_mask,
        doc_id,
        n_songs,
        full_mask_prob=weights.full_mask_prob,
        span_mask_prob=weights.span_mask_prob,
        deterministic_p=deterministic_p,
        generator=generator,
    )

    if disable_cfg_drop:
        cond_drop = None
        style_drop = None
    else:
        cond_drop = (torch.rand(n_songs, device=device) < weights.cfg_drop_prob) if weights.cfg_drop_prob > 0.0 else None
        style_drop = (torch.rand(n_songs, device=device) < weights.style_drop_prob) if weights.style_drop_prob > 0.0 else None

    rhythm_logits, nc_logits, sv_pred = model(
        masked_tokens,
        p_song,
        batch["subdiv"],
        batch["grid_cond"],
        batch["beat_pos"],
        batch["global_cond"],
        mask=valid_mask,
        audio_spec=batch.get("audio_spec"),
        audio_stems=batch.get("audio_stems"),
        audio_topline=batch.get("audio_topline"),
        mapper_id=batch.get("mapper_id"),
        tag_vec=batch.get("tag_vec"),
        cond_drop_mask=cond_drop,
        style_drop_mask=style_drop,
        doc_id=doc_id,
        pos_idx=pos_idx,
        block_mask=block_mask,
    )

    # 1. Exact token Negative Log-Likelihood (Cross-Entropy) on masked slots
    ce_per_slot = F.cross_entropy(
        rhythm_logits.float().reshape(-1, NUM_RHYTHM_CLASSES),
        tokens.reshape(-1),
        reduction="none",
    ).reshape_as(tokens)

    # Pure unweighted NLL for reporting + mild inverse-p ELBO weighting (clamped to [1, 3]) for training
    m_f = is_masked.float()
    denom = m_f.sum().clamp(min=1.0)
    raw_nll = (ce_per_slot * m_f).sum() / denom

    p_tok = p_song[doc_id] if doc_id is not None else p_song[:, None].expand_as(tokens)
    elbo_w = (1.0 / p_tok.float().clamp(min=0.33)).clamp(1.0, 3.0)
    loss_nll = (ce_per_slot * m_f * elbo_w).sum() / (m_f * elbo_w).sum().clamp(min=1.0)

    # 2. New-combo BCE on object starts (CIRCLE, SLIDER_HEAD, SPINNER)
    is_obj_start = valid_mask & ((tokens == TOK_CIRCLE) | (tokens == TOK_SLIDER_HEAD) | (tokens == TOK_SPINNER))
    nc_mask = is_obj_start.float()
    if nc_mask.sum() > 0:
        nc_bce = F.binary_cross_entropy_with_logits(nc_logits.float(), batch["new_combo"].float(), reduction="none")
        loss_nc = (nc_bce * nc_mask).sum() / nc_mask.sum().clamp(min=1.0)
    else:
        loss_nc = raw_nll.new_tensor(0.0)

    # 3. Slider velocity log-multiplier Smooth-L1 on SLIDER_HEAD slots
    is_sl_head = valid_mask & (tokens == TOK_SLIDER_HEAD)
    sv_mask = is_sl_head.float()
    if sv_mask.sum() > 0:
        sv_err = F.smooth_l1_loss(sv_pred.float(), batch["sv_log"].float(), reduction="none", beta=0.2)
        loss_sv = (sv_err * sv_mask).sum() / sv_mask.sum().clamp(min=1.0)
    else:
        loss_sv = raw_nll.new_tensor(0.0)

    total = loss_nll + weights.nc_weight * loss_nc + weights.sv_weight * loss_sv

    # Diagnostic metrics (active-hit F1 / onset accuracy on masked slots)
    with torch.no_grad():
        preds = rhythm_logits.argmax(dim=-1)
        gt_act = (tokens != TOK_EMPTY) & is_masked
        pr_act = (preds != TOK_EMPTY) & is_masked
        tp = (gt_act & pr_act).sum().float()
        prec = tp / pr_act.sum().float().clamp(min=1.0)
        rec = tp / gt_act.sum().float().clamp(min=1.0)
        f1 = 2.0 * prec * rec / (prec + rec).clamp(min=1e-6)
        exact_acc = ((preds == tokens) & is_masked).sum().float() / denom

    metrics = {
        "loss": float(total.detach().item()),
        "nll": float(raw_nll.detach().item()),
        "loss_nc": float(loss_nc.detach().item()),
        "loss_sv": float(loss_sv.detach().item()),
        "act_f1": float(f1.item()),
        "tok_acc": float(exact_acc.item()),
    }
    return total, metrics
