"""Iterative cosine Masked Discrete Diffusion (MDLM / MaskGIT) sampler for Stage 1 Rhythm Conformer."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch
from torch.nn import functional as F

from mapperatorinator.placement.styles import TAG_DIM, encode_tag_names
from mapperatorinator.rhythm.grid import (
    NUM_RHYTHM_CLASSES,
    TOK_CIRCLE,
    TOK_MASK,
    TOK_SLIDER_HEAD,
    TOK_SPINNER,
    BeatGridMap,
    grid_to_osu_text,
)


@torch.no_grad()
def sample_rhythm_batch(
    model,
    beat_pos: np.ndarray,
    subdiv: np.ndarray,
    grid_cond: np.ndarray,
    global_cond: np.ndarray,
    *,
    audio_spec: np.ndarray | torch.Tensor | None = None,
    audio_stems: np.ndarray | torch.Tensor | None = None,
    audio_topline: np.ndarray | torch.Tensor | None = None,
    num_candidates: int = 4,
    num_steps: int = 24,
    temperature: float = 0.88,
    cfg_scale: float = 1.35,
    unmask_mode: str = "mdlm",
    off_halfbeat_penalty: float = 1.0,
    suppress_mid_spinners: bool = True,
    mapper_id: int = 0,
    pos_tags: Iterable[str] | np.ndarray | None = None,
    neg_tags: Iterable[str] | np.ndarray | None = None,
    device: torch.device | str = "cuda",
    seed: int | None = 42,
    use_bf16: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate K full-song beat-grid rhythm plans in parallel via cosine masked diffusion.

    Returns ``(tokens [K, T] uint8, new_combo [K, T] uint8, sv_log [K, T] float32)``.
    """
    dev = torch.device(device)
    model.eval()
    t_len = int(len(subdiv))
    k = max(1, int(num_candidates))

    sub_t = torch.from_numpy(subdiv.astype(np.int64)).to(dev).unsqueeze(0).expand(k, t_len)
    gc_grid_t = torch.from_numpy(grid_cond.astype(np.float32)).to(dev).unsqueeze(0).expand(k, t_len, -1)
    bp_t = torch.from_numpy((beat_pos - beat_pos[0]).astype(np.float32)).to(dev).unsqueeze(0).expand(k, t_len)
    g_cond_t = torch.from_numpy(global_cond.astype(np.float32)).to(dev).unsqueeze(0).expand(k, -1)
    mask_t = torch.ones((k, t_len), dtype=torch.bool, device=dev)

    spec_t: torch.Tensor | None = None
    if audio_spec is not None and getattr(model.cfg, "spec_dim", 0) > 0:
        sp = torch.as_tensor(audio_spec, dtype=torch.float32, device=dev)
        if sp.ndim == 2:
            sp = sp.unsqueeze(0).expand(k, t_len, -1)
        spec_t = sp

    stems_t: torch.Tensor | None = None
    if audio_stems is not None and getattr(model.cfg, "stems_dim", 0) > 0:
        st = torch.as_tensor(audio_stems, dtype=torch.float32, device=dev)
        if st.ndim == 2:
            st = st.unsqueeze(0).expand(k, t_len, -1)
        stems_t = st

    top_t: torch.Tensor | None = None
    if audio_topline is not None and getattr(model.cfg, "topline_dim", 0) > 0:
        tp = torch.as_tensor(audio_topline, dtype=torch.float32, device=dev)
        if tp.ndim == 2:
            tp = tp.unsqueeze(0).expand(k, t_len, -1)
        top_t = tp

    use_mapper = getattr(model.cfg, "mapper_vocab_size", 0) > 0
    mapper_t = torch.full((k,), int(mapper_id), dtype=torch.long, device=dev) if use_mapper else None
    mapper_zero = torch.zeros((k,), dtype=torch.long, device=dev) if use_mapper else None

    use_tags = getattr(model.cfg, "tag_dim", 0) > 0
    pos_tag_t = neg_tag_t = None
    has_neg_tags = False
    if use_tags:
        if pos_tags is None:
            p_arr = np.zeros((TAG_DIM,), dtype=np.float32)
        elif isinstance(pos_tags, np.ndarray):
            p_arr = pos_tags.astype(np.float32)
        else:
            p_arr = encode_tag_names(pos_tags)
        pos_tag_t = torch.from_numpy(p_arr).to(dev).unsqueeze(0).expand(k, -1)

        if neg_tags is not None:
            n_arr = neg_tags.astype(np.float32) if isinstance(neg_tags, np.ndarray) else encode_tag_names(neg_tags)
            if float(np.abs(n_arr).sum()) > 1e-4:
                has_neg_tags = True
                neg_tag_t = torch.from_numpy(n_arr).to(dev).unsqueeze(0).expand(k, -1)
        if neg_tag_t is None:
            neg_tag_t = torch.zeros((k, TAG_DIM), dtype=torch.float32, device=dev)

    gen = torch.Generator(device=dev)
    if seed is not None:
        gen.manual_seed(int(seed))

    amp_enabled = bool(use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    tokens = torch.full((k, t_len), TOK_MASK, dtype=torch.long, device=dev)

    def _forward_cfg(cur_tokens: torch.Tensor, p_val: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_vec = torch.full((k,), float(p_val), device=dev, dtype=torch.float32)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if abs(cfg_scale - 1.0) > 1e-4:
                tok2 = torch.cat([cur_tokens, cur_tokens], dim=0)
                p2 = torch.cat([p_vec, p_vec], dim=0)
                sub2 = torch.cat([sub_t, sub_t], dim=0)
                gcg2 = torch.cat([gc_grid_t, gc_grid_t], dim=0)
                bp2 = torch.cat([bp_t, bp_t], dim=0)
                gc2 = torch.cat([g_cond_t, g_cond_t], dim=0)
                m2 = torch.cat([mask_t, mask_t], dim=0)
                sp2 = torch.cat([spec_t, spec_t], dim=0) if spec_t is not None else None
                st2 = torch.cat([stems_t, stems_t], dim=0) if stems_t is not None else None
                tp2 = torch.cat([top_t, top_t], dim=0) if top_t is not None else None
                mid2 = torch.cat([mapper_t, mapper_zero], dim=0) if mapper_t is not None else None
                tag2 = torch.cat([pos_tag_t, neg_tag_t], dim=0) if pos_tag_t is not None else None
                cd2 = torch.cat(
                    [torch.zeros(k, dtype=torch.bool, device=dev), torch.ones(k, dtype=torch.bool, device=dev)],
                    dim=0,
                )
                sd2 = torch.cat(
                    [
                        torch.zeros(k, dtype=torch.bool, device=dev),
                        torch.full((k,), not has_neg_tags, dtype=torch.bool, device=dev),
                    ],
                    dim=0,
                )
                rl2, nc2, sv2 = model(
                    tok2, p2, sub2, gcg2, bp2, gc2,
                    mask=m2, audio_spec=sp2, audio_stems=st2, audio_topline=tp2,
                    mapper_id=mid2, tag_vec=tag2,
                    cond_drop_mask=cd2, style_drop_mask=sd2,
                )
                rl_pos, rl_neg = rl2.chunk(2, dim=0)
                nc_pos, _ = nc2.chunk(2, dim=0)
                sv_pos, _ = sv2.chunk(2, dim=0)
                rl = rl_neg + cfg_scale * (rl_pos - rl_neg)
                return rl.float(), nc_pos.float(), sv_pos.float()
            rl, nc, sv = model(
                cur_tokens, p_vec, sub_t, gc_grid_t, bp_t, g_cond_t,
                mask=mask_t, audio_spec=spec_t, audio_stems=stems_t, audio_topline=top_t,
                mapper_id=mapper_t, tag_vec=pos_tag_t,
            )
            return rl.float(), nc.float(), sv.float()

    temp = max(0.05, float(temperature))
    steps = max(1, int(num_steps))
    # Penalize only 1/4 (subdiv 3, 9) and 1/8 (subdiv 1, 5, 7, 11) off-halfbeat bursts,
    # leaving 1/3 triplets (4, 8) and 1/6 (2, 10) unpenalized so triplet bridges stay locked!
    off_half_mask = ((sub_t % 2) == 1).float()  # (K, T): odd subdivs = {1, 3, 5, 7, 9, 11} = off-halfbeat 1/4 & 1/8!
    mid_spin_end = int(0.90 * t_len)

    for s in range(steps):
        cur_mask = tokens == TOK_MASK
        n_masked_now = int(cur_mask[0].sum().item())
        if n_masked_now == 0:
            break
        p_now = float(n_masked_now) / float(max(1, t_len))
        logits, _nc, _sv = _forward_cfg(tokens, p_now)
        if off_halfbeat_penalty != 0.0:
            logits[..., TOK_CIRCLE] = logits[..., TOK_CIRCLE] - float(off_halfbeat_penalty) * off_half_mask
            logits[..., TOK_SLIDER_HEAD] = logits[..., TOK_SLIDER_HEAD] - float(off_halfbeat_penalty) * off_half_mask
        if suppress_mid_spinners and mid_spin_end > 0:
            logits[:, :mid_spin_end, TOK_SPINNER] = logits[:, :mid_spin_end, TOK_SPINNER] - 6.0

        # Sample candidate tokens on masked slots
        probs = F.softmax(logits / temp, dim=-1)
        flat_probs = probs.reshape(-1, NUM_RHYTHM_CLASSES)
        sampled = torch.multinomial(flat_probs, num_samples=1, generator=gen).reshape(k, t_len)
        sampled_logp = torch.log(probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1).clamp(min=1e-7))

        # Exact MDLM reverse process: linear uniform-random unmasking matches the training
        # mask distribution (avoiding MaskGIT confidence bias that commits EMPTY/CIRCLE before
        # multi-slot sliders and causes runaway 1/4 deathstreams).
        if unmask_mode == "mdlm":
            next_ratio = 1.0 - float(s + 1) / float(steps)
        else:
            next_ratio = math.cos(0.5 * math.pi * float(s + 1) / float(steps))
        n_keep_masked = 0 if (s == steps - 1) else int(round(next_ratio * t_len))
        n_keep_masked = max(0, min(n_keep_masked, n_masked_now - 1))

        if n_keep_masked == 0:
            tokens = torch.where(cur_mask, sampled, tokens)
            break

        if unmask_mode == "mdlm":
            # Uniform random unmasking order (exact MDLM ancestral reverse transition)
            score = torch.rand(sampled_logp.shape, device=dev, dtype=torch.float32, generator=gen)
            score = torch.where(cur_mask, score, torch.full_like(score, 1e9))
        else:
            # Legacy MaskGIT confidence + annealed Gumbel jitter
            gumbel_scale = max(0.0, 1.0 - float(s + 1) / float(steps)) * temp
            u = torch.empty_like(sampled_logp).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
            gumbel = -torch.log(-torch.log(u))
            score = sampled_logp + gumbel_scale * gumbel
            score = torch.where(cur_mask, score, torch.full_like(score, 1e9))

        # Keep the lowest-scoring n_keep_masked slots masked; commit the rest!
        _vals, low_idx = torch.topk(score, k=n_keep_masked, dim=-1, largest=False)
        still_masked = torch.zeros_like(cur_mask)
        still_masked.scatter_(1, low_idx, True)
        commit = cur_mask & (~still_masked)
        tokens = torch.where(commit, sampled, tokens)

    # Final clean pass at p=0.05 to predict calibrated new_combo & SV on the finalized rhythm
    _rl, nc_logits, sv_pred = _forward_cfg(tokens, 0.05)
    nc_out = (torch.sigmoid(nc_logits) > 0.45).to(torch.uint8)
    sv_out = sv_pred.clamp(-0.8, 0.8)
    return tokens.to(torch.uint8).cpu().numpy(), nc_out.cpu().numpy(), sv_out.cpu().numpy()
