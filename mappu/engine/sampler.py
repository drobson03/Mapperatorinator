"""Fast KV-cached autoregressive Mappu sampler with CFG, hard playfield/physics masking, and rosu-pp Best-of-K."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from mappu.beatmap.metrics import compute_beatmap_metrics, osu_content_stack_metrics
from mappu.beatmap.rosu_blood import blood_score_candidate
from mappu.engine.model import MappuModel
from mappu.engine.schema import (
    ANGLE_VOCAB,
    CHORD_RATIO_VOCAB,
    C_ALONG_VOCAB,
    C_PERP_VOCAB,
    C_PERP_ZERO_BIN,
    DELTA_EOS,
    DELTA_MAX_GAP,
    DELTA_SKIP_48,
    DELTA_VOCAB,
    DIST_VOCAB,
    MIN_SLIDER_SCALE_PX,
    OBJ_CIRCLE,
    OBJ_SLIDER,
    OBJ_SPINNER,
    PLAYFIELD_H,
    PLAYFIELD_W,
    PREV_BOS,
    PREV_CIRCLE,
    PREV_SKIP,
    PREV_SLIDER,
    PREV_SPINNER,
    REPEAT_VOCAB,
    SLIDER_EXIT_VOCAB,
    SPAN_VOCAB,
    SV_DEFAULT_BIN,
    SV_TABLE,
    SV_VOCAB,
    TYPE_NC_VOCAB,
    advance_slider_cursor,
    compute_valid_polar_masks,
    compute_valid_slider_exit_mask,
    decode_to_osu,
    decode_slider_local_curve,
    dequantize_angle,
    dequantize_dist,
    encode_cursor_state,
    wrap_angle,
)
from mappu.rhythm.grid import SLOTS_PER_BEAT


def _sample_categorical(
    logits: torch.Tensor,
    *,
    temperature: float = 0.9,
    top_p: float = 0.92,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Nucleus (top-p) categorical sampling with hard boolean validity mask `(B, V)`."""
    x = logits.float().clone()
    if valid_mask is not None:
        # Guard against all-False rows
        any_ok = valid_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(any_ok, valid_mask, torch.ones_like(valid_mask))
        x = x.masked_fill(~safe_mask, -1e9)

    if temperature <= 1e-4:
        return x.argmax(dim=-1)

    x = x / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(x, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = probs.cumsum(dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        x = torch.full_like(x, -1e9)
        x.scatter_(-1, sorted_idx, sorted_logits)

    probs = F.softmax(x, dim=-1)
    # Numerical safety fallback
    bad = torch.isnan(probs).any(dim=-1) | (probs.sum(dim=-1) <= 0.0)
    if bad.any():
        probs = torch.where(bad[:, None], F.softmax(logits.float(), dim=-1), probs)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _apply_cfg(logits: torch.Tensor, cfg_scale: float, n_cand: int) -> torch.Tensor:
    if cfg_scale == 1.0:
        return logits[:n_cand]
    pos = logits[:n_cand]
    neg = logits[n_cand:]
    return neg + float(cfg_scale) * (pos - neg)


@torch.no_grad()
def sample_candidates(
    model: MappuModel,
    *,
    spec: np.ndarray,
    grid_cond: np.ndarray,
    beat_pos: np.ndarray,
    slot_time_ms: np.ndarray,
    global_cond: np.ndarray,
    slider_multiplier: float = 1.7,
    stems: np.ndarray | None = None,
    topline: np.ndarray | None = None,
    mapper_id: int = 0,
    pos_tag_vec: np.ndarray | None = None,
    neg_tag_vec: np.ndarray | None = None,
    num_candidates: int = 4,
    temperature: float = 0.90,
    top_p: float = 0.93,
    cfg_scale: float = 1.25,
    rhythm_cfg_scale: float = 1.0,
    apply_physics: bool = True,
    max_steps: int = 2048,
    seed: int = 42,
    device: torch.device | str = "cuda",
) -> list[list[dict[str, Any]]]:
    """Generate `num_candidates` full-song osu! hit-object sequences in parallel using KV-cached decoding."""
    device = torch.device(device)
    model.eval()
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    raw_T = len(slot_time_ms)
    T = int(((raw_T + SLOTS_PER_BEAT - 1) // SLOTS_PER_BEAT) * SLOTS_PER_BEAT)
    pad = T - raw_T

    def _pad_arr(arr: np.ndarray | torch.Tensor) -> torch.Tensor:
        t = arr.float().cpu() if isinstance(arr, torch.Tensor) else torch.from_numpy(np.asarray(arr, dtype=np.float32))
        if pad > 0:
            if t.ndim == 1:
                t = F.pad(t, (0, pad), value=float(t[-1]) if len(t) else 0.0)
            else:
                t = F.pad(t, (0, 0, 0, pad), value=0.0)
        return t.unsqueeze(0).to(device)

    spec_t = _pad_arr(spec)
    grid_t = _pad_arr(grid_cond)
    bp_t = _pad_arr(beat_pos)
    slot_mask = torch.zeros(1, T, dtype=torch.bool, device=device)
    slot_mask[0, :raw_T] = True
    stems_t = _pad_arr(stems) if stems is not None else None
    topline_t = _pad_arr(topline) if topline is not None else None

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast("cpu", enabled=False)

    K = max(1, int(num_candidates))
    use_cfg = abs(float(cfg_scale) - 1.0) > 1e-4
    B_eff = 2 * K if use_cfg else K

    with autocast_ctx:
        enc_1 = model.encode_song(spec_t, grid_t, bp_t, slot_mask, stems=stems_t, topline=topline_t)
        enc_cache = {
            "h_fine": enc_1["h_fine"].expand(B_eff, -1, -1),
            "h_fine_down": enc_1["h_fine_down"].expand(B_eff, -1, -1),
            "h_beat": enc_1["h_beat"].expand(B_eff, -1, -1),
            "beat_mask": enc_1["beat_mask"].expand(B_eff, -1),
            "cross_kvs": [
                (kx.expand(B_eff, -1, -1, -1), vx.expand(B_eff, -1, -1, -1))
                for kx, vx in enc_1["cross_kvs"]
            ],
        }

        gc = torch.from_numpy(np.asarray(global_cond, dtype=np.float32)).to(device).unsqueeze(0).expand(K, -1)
        m_pos = torch.full((K,), int(mapper_id), dtype=torch.long, device=device)
        t_pos = (
            torch.from_numpy(np.asarray(pos_tag_vec, dtype=np.float32)).to(device).unsqueeze(0).expand(K, -1)
            if pos_tag_vec is not None
            else torch.zeros(K, model.cfg.tag_dim, dtype=torch.float32, device=device)
        )
        if use_cfg:
            gc_all = torch.cat([gc, gc], dim=0)
            m_all = torch.cat([m_pos, torch.zeros_like(m_pos)], dim=0)
            t_neg = (
                torch.from_numpy(np.asarray(neg_tag_vec, dtype=np.float32)).to(device).unsqueeze(0).expand(K, -1)
                if neg_tag_vec is not None
                else torch.zeros_like(t_pos)
            )
            t_all = torch.cat([t_pos, t_neg], dim=0)
            # Drop global cond only when no explicit negative tags are provided
            c_drop = torch.cat(
                [
                    torch.zeros(K, dtype=torch.bool, device=device),
                    torch.full((K,), neg_tag_vec is None, dtype=torch.bool, device=device),
                ],
                dim=0,
            )
            cond = model.build_cond(gc_all, m_all, t_all, cond_drop_mask=c_drop)
        else:
            cond = model.build_cond(gc, m_pos, t_pos)

        kv_caches: list[dict[str, torch.Tensor]] = [{} for _ in range(model.cfg.dec_layers)]
        mh = model.micro_head

        # Per-candidate physical state
        cur_slots = [0] * K
        ex_list = [256.0] * K
        ey_list = [192.0] * K
        theta_list = [0.0] * K
        prev_kind_list = [PREV_BOS] * K
        prev_odd_list = [False] * K
        prev_dist_list = [0.0] * K
        finished = [False] * K
        all_events: list[list[dict[str, Any]]] = [[] for _ in range(K)]

        prev_obj_emb_k = model.bos_obj_emb.expand(K, 1, -1).squeeze(1).to(enc_1["h_fine"].dtype)
        sm = max(0.3, float(slider_multiplier))

        for step_i in range(max_steps):
            if all(finished):
                break

            cstates_np = np.stack(
                [
                    encode_cursor_state(
                        ex_list[k], ey_list[k], theta_list[k],
                        prev_kind_list[k], prev_odd_list[k], prev_dist_list[k],
                    )
                    for k in range(K)
                ],
                axis=0,
            )
            cstates_t = torch.from_numpy(cstates_np).to(device)
            p_slots_t = torch.tensor(cur_slots, dtype=torch.long, device=device)
            s_bp_t = torch.tensor([float(beat_pos[min(raw_T - 1, s)]) for s in cur_slots], dtype=torch.float32, device=device)

            if use_cfg:
                prev_in = torch.cat([prev_obj_emb_k, prev_obj_emb_k], dim=0)
                cs_in = torch.cat([cstates_t, cstates_t], dim=0)
                ps_in = torch.cat([p_slots_t, p_slots_t], dim=0)
                bp_in = torch.cat([s_bp_t, s_bp_t], dim=0)
            else:
                prev_in, cs_in, ps_in, bp_in = prev_obj_emb_k, cstates_t, p_slots_t, s_bp_t

            z = model.decode_step(
                step_idx=step_i,
                prev_obj_emb=prev_in,
                cursor_state=cs_in,
                prev_end_slot=ps_in,
                step_beat_pos=bp_in,
                cond=cond,
                enc_cache=enc_cache,
                kv_caches=kv_caches,
            )

            # ---- Micro-step 0: delta_tok ----
            s0 = mh.z_proj(z).unsqueeze(1)  # (B_eff, 1, d_inner)
            h0 = mh.run_prefix(s0)[:, -1]
            delta_logits = _apply_cfg(mh.head_delta(h0), rhythm_cfg_scale if use_cfg else 1.0, K)

            delta_mask = torch.ones(K, DELTA_VOCAB, dtype=torch.bool, device=device)
            for k in range(K):
                if finished[k]:
                    delta_mask[k, :] = False
                    delta_mask[k, DELTA_EOS] = True
                    continue
                rem = (raw_T - 1) - cur_slots[k]
                if rem <= 1:
                    delta_mask[k, :] = False
                    delta_mask[k, DELTA_EOS] = True
                    continue
                # Disallow 0-gap overlaps after circles/bos/skips
                if prev_kind_list[k] in (PREV_CIRCLE, PREV_SKIP) or cur_slots[k] > 0:
                    delta_mask[k, 0] = False
                # Prevent gaps beyond song end
                if rem < DELTA_MAX_GAP:
                    delta_mask[k, rem + 1 : DELTA_MAX_GAP + 1] = False
                if rem <= 48:
                    delta_mask[k, DELTA_SKIP_48] = False
                # Prevent premature EOS before 90% of song
                if cur_slots[k] < int(0.90 * raw_T):
                    delta_mask[k, DELTA_EOS] = False

            delta_tok = _sample_categorical(delta_logits, temperature=temperature, top_p=top_p, valid_mask=delta_mask)

            # Compute cur_start_slot for every candidate
            start_slots = []
            for k in range(K):
                dtok = int(delta_tok[k].item())
                if dtok == DELTA_EOS:
                    finished[k] = True
                    start_slots.append(cur_slots[k])
                elif dtok == DELTA_SKIP_48:
                    start_slots.append(min(raw_T - 1, cur_slots[k] + 48))
                else:
                    start_slots.append(min(raw_T - 1, cur_slots[k] + dtok))
            start_slots_t = torch.tensor(start_slots, dtype=torch.long, device=device)
            cur_audio_k = model.gather_cur_audio(enc_1["h_fine"].expand(K, -1, -1), start_slots_t.unsqueeze(1)).squeeze(1)

            dtok_eff = torch.cat([delta_tok, delta_tok], dim=0) if use_cfg else delta_tok
            ca_eff = torch.cat([cur_audio_k, cur_audio_k], dim=0) if use_cfg else cur_audio_k

            # ---- Micro-step 1: type_nc ----
            s1 = (mh.emb_delta(dtok_eff) + mh.cur_audio_proj(ca_eff)).unsqueeze(1)
            seq = torch.cat([s0, s1], dim=1)
            h1 = mh.run_prefix(seq)[:, -1]
            type_logits = _apply_cfg(mh.head_type_nc(h1), rhythm_cfg_scale if use_cfg else 1.0, K)
            # Suppress mid-song spinners outside final 10% of track
            for k in range(K):
                if start_slots[k] < int(0.90 * raw_T):
                    type_logits[k, 4:6] -= 6.0
            type_nc = _sample_categorical(type_logits, temperature=temperature, top_p=top_p)

            # ---- Micro-step 2: span & repeats ----
            tnc_eff = torch.cat([type_nc, type_nc], dim=0) if use_cfg else type_nc
            seq = torch.cat([seq, mh.emb_type_nc(tnc_eff).unsqueeze(1)], dim=1)
            h2 = mh.run_prefix(seq)[:, -1]
            span_logits = _apply_cfg(mh.head_span(h2), cfg_scale, K)
            rep_logits = _apply_cfg(mh.head_repeat(h2), cfg_scale, K)

            span_mask = torch.ones(K, SPAN_VOCAB, dtype=torch.bool, device=device)
            span_mask[:, 0] = False  # Valid sliders/spinners always have span >= 1
            for k in range(K):
                ot = int(type_nc[k].item()) // 2
                if ot == OBJ_CIRCLE:
                    span_mask[k, :] = False
                    span_mask[k, 0] = True
                elif ot == OBJ_SLIDER:
                    rem = max(1, (raw_T - 1) - start_slots[k])
                    if rem < SPAN_VOCAB - 1:
                        span_mask[k, rem + 1 :] = False
                elif ot == OBJ_SPINNER:
                    # Spinner duration >= 12 ticks (1 beat)
                    span_mask[k, 1:3] = False
            span_tok = _sample_categorical(span_logits, temperature=temperature, top_p=top_p, valid_mask=span_mask)
            rep_tok = _sample_categorical(rep_logits, temperature=temperature, top_p=top_p)
            for k in range(K):
                ot = int(type_nc[k].item()) // 2
                if ot != OBJ_SLIDER:
                    rep_tok[k] = 0
                else:
                    # Ensure slider doesn't run past song end
                    sp = max(1, int(span_tok[k].item()))
                    max_r = max(1, min(REPEAT_VOCAB, ((raw_T - 1) - start_slots[k]) // sp))
                    if int(rep_tok[k].item()) + 1 > max_r:
                        rep_tok[k] = max_r - 1

            # ---- Micro-step 3: sv_tok ----
            sp_eff = torch.cat([span_tok, span_tok], dim=0) if use_cfg else span_tok
            rp_eff = torch.cat([rep_tok, rep_tok], dim=0) if use_cfg else rep_tok
            seq = torch.cat([seq, (mh.emb_span(sp_eff) + mh.emb_repeat(rp_eff)).unsqueeze(1)], dim=1)
            h3 = mh.run_prefix(seq)[:, -1]
            sv_logits = _apply_cfg(mh.head_sv(h3), cfg_scale, K)
            sv_tok = _sample_categorical(sv_logits, temperature=temperature, top_p=top_p)
            for k in range(K):
                if int(type_nc[k].item()) // 2 != OBJ_SLIDER:
                    sv_tok[k] = SV_DEFAULT_BIN

            # ---- Micro-step 4: polar_dist & dist_res (with hard boundary + physics mask!) ----
            sv_eff = torch.cat([sv_tok, sv_tok], dim=0) if use_cfg else sv_tok
            seq = torch.cat([seq, mh.emb_sv(sv_eff).unsqueeze(1)], dim=1)
            h4 = mh.run_prefix(seq)[:, -1]
            dist_logits = _apply_cfg(mh.head_dist(h4), cfg_scale, K)
            dist_res_pred = (0.5 * torch.tanh(mh.head_dist_res(h4[:K]).squeeze(-1))).float()

            dist_mask_np = np.ones((K, DIST_VOCAB), dtype=bool)
            pair_masks_np = np.ones((K, DIST_VOCAB, ANGLE_VOCAB), dtype=bool)
            for k in range(K):
                dt_tail = max(
                    1.0,
                    float(slot_time_ms[start_slots[k]] - slot_time_ms[cur_slots[k]]),
                )
                vd, vp = compute_valid_polar_masks(
                    ex_list[k],
                    ey_list[k],
                    theta_list[k],
                    dt_tail_ms=dt_tail,
                    prev_was_slider=(prev_kind_list[k] == PREV_SLIDER),
                    margin=24.0,
                    apply_physics=apply_physics,
                )
                dist_mask_np[k] = vd
                pair_masks_np[k] = vp

            dist_tok = _sample_categorical(
                dist_logits,
                temperature=temperature,
                top_p=top_p,
                valid_mask=torch.from_numpy(dist_mask_np).to(device),
            )
            dist_res = torch.where(dist_tok > 0, dist_res_pred, torch.zeros_like(dist_res_pred))

            # ---- Micro-step 5: polar_angle & angle_res (boundary + physics masked for chosen dist!) ----
            d_eff = torch.cat([dist_tok, dist_tok], dim=0) if use_cfg else dist_tok
            dr_eff = torch.cat([dist_res, dist_res], dim=0) if use_cfg else dist_res
            seq = torch.cat(
                [seq, (mh.emb_dist(d_eff) + mh.proj_dist_res(dr_eff.unsqueeze(-1).to(seq.dtype))).unsqueeze(1)],
                dim=1,
            )
            h5 = mh.run_prefix(seq)[:, -1]
            ang_logits = _apply_cfg(mh.head_angle(h5), cfg_scale, K)
            ang_res_pred = (0.5 * torch.tanh(mh.head_angle_res(h5[:K]).squeeze(-1))).float()

            ang_mask_np = np.ones((K, ANGLE_VOCAB), dtype=bool)
            for k in range(K):
                ang_mask_np[k] = pair_masks_np[k, int(dist_tok[k].item())]
            angle_tok = _sample_categorical(
                ang_logits,
                temperature=temperature,
                top_p=top_p,
                valid_mask=torch.from_numpy(ang_mask_np).to(device),
            )
            angle_res = torch.where(dist_tok > 0, ang_res_pred, torch.zeros_like(ang_res_pred))

            # Compute provisional head (hx, hy) and incoming theta_in for slider exit-angle masking
            hx_list, hy_list, theta_in_list, pl_list = [], [], [], []
            for k in range(K):
                db = int(dist_tok[k].item())
                d_px = dequantize_dist(db, float(dist_res[k].item()))
                if db == 0:
                    hx, hy = ex_list[k], ey_list[k]
                    th_in = theta_list[k]
                else:
                    rel_a = dequantize_angle(int(angle_tok[k].item()), float(angle_res[k].item()))
                    abs_a = wrap_angle(theta_list[k] + rel_a)
                    hx = float(np.clip(ex_list[k] + d_px * math.cos(abs_a), 8.0, PLAYFIELD_W - 8.0))
                    hy = float(np.clip(ey_list[k] + d_px * math.sin(abs_a), 8.0, PLAYFIELD_H - 8.0))
                    th_in = abs_a
                hx_list.append(hx)
                hy_list.append(hy)
                theta_in_list.append(th_in)

                if int(type_nc[k].item()) // 2 == OBJ_SLIDER:
                    sp = max(1, int(span_tok[k].item()))
                    rp = int(rep_tok[k].item()) + 1
                    e_s = min(raw_T - 1, start_slots[k] + sp * rp)
                    sb = max(1e-3, (float(beat_pos[e_s]) - float(beat_pos[start_slots[k]])) / rp)
                    svm = float(SV_TABLE[int(sv_tok[k].item())])
                    pl_list.append(max(MIN_SLIDER_SCALE_PX, sb * 100.0 * sm * svm))
                else:
                    pl_list.append(0.0)

            # ---- Micro-step 6: slider_exit_angle ----
            a_eff = torch.cat([angle_tok, angle_tok], dim=0) if use_cfg else angle_tok
            ar_eff = torch.cat([angle_res, angle_res], dim=0) if use_cfg else angle_res
            seq = torch.cat(
                [seq, (mh.emb_angle(a_eff) + mh.proj_angle_res(ar_eff.unsqueeze(-1).to(seq.dtype))).unsqueeze(1)],
                dim=1,
            )
            h6 = mh.run_prefix(seq)[:, -1]
            exit_logits = _apply_cfg(mh.head_exit_ang(h6), cfg_scale, K)

            exit_mask_np = np.ones((K, SLIDER_EXIT_VOCAB), dtype=bool)
            for k in range(K):
                if int(type_nc[k].item()) // 2 == OBJ_SLIDER:
                    exit_mask_np[k] = compute_valid_slider_exit_mask(
                        hx_list[k], hy_list[k], theta_in_list[k], pl_list[k], margin=12.0
                    )
            exit_ang_tok = _sample_categorical(
                exit_logits,
                temperature=temperature,
                top_p=top_p,
                valid_mask=torch.from_numpy(exit_mask_np).to(device),
            )

            # ---- Micro-step 7: chord_ratio & c1_along ----
            ex_eff = torch.cat([exit_ang_tok, exit_ang_tok], dim=0) if use_cfg else exit_ang_tok
            seq = torch.cat([seq, mh.emb_exit_ang(ex_eff).unsqueeze(1)], dim=1)
            h7 = mh.run_prefix(seq)[:, -1]
            cr_tok = _sample_categorical(_apply_cfg(mh.head_chord_ratio(h7), cfg_scale, K), temperature=temperature, top_p=top_p)
            c1a_tok = _sample_categorical(_apply_cfg(mh.head_c1_along(h7), cfg_scale, K), temperature=temperature, top_p=top_p)

            # ---- Micro-step 8: c1_perp & c2_along ----
            cr_eff = torch.cat([cr_tok, cr_tok], dim=0) if use_cfg else cr_tok
            c1a_eff = torch.cat([c1a_tok, c1a_tok], dim=0) if use_cfg else c1a_tok
            seq = torch.cat([seq, (mh.emb_chord_ratio(cr_eff) + mh.emb_c1_along(c1a_eff)).unsqueeze(1)], dim=1)
            h8 = mh.run_prefix(seq)[:, -1]
            c1p_tok = _sample_categorical(_apply_cfg(mh.head_c1_perp(h8), cfg_scale, K), temperature=temperature, top_p=top_p)
            c2a_tok = _sample_categorical(_apply_cfg(mh.head_c2_along(h8), cfg_scale, K), temperature=temperature, top_p=top_p)

            # ---- Micro-step 9: c2_perp ----
            c1p_eff = torch.cat([c1p_tok, c1p_tok], dim=0) if use_cfg else c1p_tok
            c2a_eff = torch.cat([c2a_tok, c2a_tok], dim=0) if use_cfg else c2a_tok
            seq = torch.cat([seq, (mh.emb_c1_perp(c1p_eff) + mh.emb_c2_along(c2a_eff)).unsqueeze(1)], dim=1)
            h9 = mh.run_prefix(seq)[:, -1]
            c2p_tok = _sample_categorical(_apply_cfg(mh.head_c2_perp(h9), cfg_scale, K), temperature=temperature, top_p=top_p)

            # Zero out unused slider/object tokens on skips/circles so summary embedding matches training!
            for k in range(K):
                dtok = int(delta_tok[k].item())
                if finished[k] or dtok == DELTA_EOS:
                    continue
                if dtok == DELTA_SKIP_48:
                    cur_slots[k] = start_slots[k]
                    prev_kind_list[k] = PREV_SKIP
                    prev_odd_list[k] = False
                    type_nc[k] = 0
                    span_tok[k] = 0
                    rep_tok[k] = 0
                    sv_tok[k] = SV_DEFAULT_BIN
                    dist_tok[k] = 0
                    angle_tok[k] = ANGLE_VOCAB // 2
                    exit_ang_tok[k] = SLIDER_EXIT_VOCAB // 2
                    cr_tok[k] = CHORD_RATIO_VOCAB - 1
                    c1p_tok[k] = C_PERP_ZERO_BIN
                    c2p_tok[k] = C_PERP_ZERO_BIN
                    continue

                s_slot = start_slots[k]
                t_ms = float(slot_time_ms[s_slot])
                tnc = int(type_nc[k].item())
                ot = tnc // 2
                nc = bool(tnc % 2)
                if not all_events[k]:
                    nc = True

                if ot == OBJ_SPINNER:
                    sp = max(1, int(span_tok[k].item()))
                    e_slot = min(raw_T - 1, s_slot + sp * 4)
                    all_events[k].append({
                        "obj_type": OBJ_SPINNER,
                        "new_combo": nc,
                        "time_ms": t_ms,
                        "end_time_ms": float(slot_time_ms[e_slot]),
                        "x": 256.0,
                        "y": 192.0,
                    })
                    cur_slots[k] = e_slot
                    ex_list[k], ey_list[k] = 256.0, 192.0
                    prev_kind_list[k] = PREV_SPINNER
                    prev_odd_list[k] = False
                    prev_dist_list[k] = 0.0
                    dist_tok[k] = 0
                    angle_tok[k] = ANGLE_VOCAB // 2
                    exit_ang_tok[k] = SLIDER_EXIT_VOCAB // 2
                    cr_tok[k] = CHORD_RATIO_VOCAB - 1
                    c1p_tok[k] = C_PERP_ZERO_BIN
                    c2p_tok[k] = C_PERP_ZERO_BIN
                elif ot == OBJ_CIRCLE:
                    hx, hy, th_in = hx_list[k], hy_list[k], theta_in_list[k]
                    d_px = math.hypot(hx - ex_list[k], hy - ey_list[k])
                    all_events[k].append({
                        "obj_type": OBJ_CIRCLE,
                        "new_combo": nc,
                        "time_ms": t_ms,
                        "end_time_ms": t_ms,
                        "x": hx,
                        "y": hy,
                    })
                    cur_slots[k] = s_slot
                    ex_list[k], ey_list[k] = hx, hy
                    theta_list[k] = th_in
                    prev_kind_list[k] = PREV_CIRCLE
                    prev_odd_list[k] = False
                    prev_dist_list[k] = d_px
                    exit_ang_tok[k] = SLIDER_EXIT_VOCAB // 2
                    cr_tok[k] = CHORD_RATIO_VOCAB - 1
                    c1p_tok[k] = C_PERP_ZERO_BIN
                    c2p_tok[k] = C_PERP_ZERO_BIN
                else:
                    hx, hy, th_in = hx_list[k], hy_list[k], theta_in_list[k]
                    d_px = math.hypot(hx - ex_list[k], hy - ey_list[k])
                    sp = max(1, int(span_tok[k].item()))
                    rp = int(rep_tok[k].item()) + 1
                    svm = float(SV_TABLE[int(sv_tok[k].item())])
                    e_slot = min(raw_T - 1, s_slot + sp * rp)
                    pl = pl_list[k]
                    u_vec, _ = decode_slider_local_curve(
                        th_in,
                        int(exit_ang_tok[k].item()),
                        int(cr_tok[k].item()),
                        int(c1a_tok[k].item()),
                        int(c1p_tok[k].item()),
                        int(c2a_tok[k].item()),
                        int(c2p_tok[k].item()),
                    )
                    all_events[k].append({
                        "obj_type": OBJ_SLIDER,
                        "new_combo": nc,
                        "time_ms": t_ms,
                        "end_time_ms": float(slot_time_ms[e_slot]),
                        "x": hx,
                        "y": hy,
                        "pixel_length": pl,
                        "repeats": rp,
                        "sv_mult": svm,
                        "u_vec": u_vec,
                    })
                    cur_slots[k] = e_slot
                    ex_list[k], ey_list[k], theta_list[k] = advance_slider_cursor(
                        hx, hy, u_vec, pl, rp, th_in
                    )
                    prev_kind_list[k] = PREV_SLIDER
                    prev_odd_list[k] = (rp % 2 == 1)
                    prev_dist_list[k] = d_px

            prev_obj_emb_k = model.embed_object_summary(
                delta_tok, type_nc, span_tok, rep_tok, sv_tok,
                dist_tok, angle_tok, exit_ang_tok, cr_tok, c1p_tok, c2p_tok,
            )

    return all_events


def select_best_candidate(
    candidates: Sequence[list[dict[str, Any]]],
    *,
    slot_time_ms: np.ndarray,
    beat_pos: np.ndarray,
    redlines: Sequence[tuple[float, float, int]],
    target_sr: float,
    osu_kwargs: dict[str, Any],
) -> tuple[str, dict[str, Any], int]:
    """Score all generated candidates with Blood rosu-pp + stacking/playability metrics and pick the best."""
    best_osu = ""
    best_info: dict[str, Any] = {}
    best_idx = 0
    best_score = float("inf")

    for i, evs in enumerate(candidates):
        if len(evs) < 10:
            continue
        osu_text = decode_to_osu(
            slot_time_ms=slot_time_ms,
            beat_pos=beat_pos,
            redlines=redlines,
            events=evs,
            **osu_kwargs,
        )
        cs = float(osu_kwargs.get("circle_size", 4.0))
        scored = blood_score_candidate(osu_text, target_sr=float(target_sr), circle_size=cs, lazer=True)
        if scored is not None:
            r, consec_ov, score = scored
            if r.stars <= 0.1:
                continue
            info = {
                "sr": round(float(r.stars), 3),
                "pp": round(float(r.pp), 1),
                "aim_sr": round(float(r.aim), 3),
                "speed_sr": round(float(r.speed), 3),
                "objects": len(evs),
                "ov1r_pct": round(consec_ov * 100.0, 1),
                "consec_ov_pct": round(consec_ov * 100.0, 1),
                "score": round(float(score), 4),
            }
        else:
            m = compute_beatmap_metrics(content=osu_text, lazer=True)
            sm = osu_content_stack_metrics(osu_text)
            if m is None or m.stars <= 0.1:
                continue
            sr_err = abs(m.stars - float(target_sr))
            mean_strain = max(m.mean_aim_strain, m.mean_speed_strain, 1.0)
            peak_strain = max(m.max_aim_strain, m.max_speed_strain)
            spike_pen = 0.15 * max(0.0, (peak_strain / mean_strain) - 2.6)
            stack_pen = 1.5 * max(0.0, sm["consec_overlap"] - 0.14)
            score = sr_err + spike_pen + stack_pen

            info = {
                "sr": round(float(m.stars), 3),
                "pp": round(float(m.pp), 1),
                "aim_sr": round(float(m.aim), 3),
                "speed_sr": round(float(m.speed), 3),
                "objects": len(evs),
                "ov1r_pct": round(sm["overlap_1r"] * 100.0, 1),
                "consec_ov_pct": round(sm["consec_overlap"] * 100.0, 1),
                "score": round(float(score), 4),
            }
        if score < best_score:
            best_score = score
            best_osu = osu_text
            best_info = info
            best_idx = i

    if not best_osu:
        best_osu = decode_to_osu(
            slot_time_ms=slot_time_ms,
            beat_pos=beat_pos,
            redlines=redlines,
            events=candidates[0] if candidates else [],
            **osu_kwargs,
        )
        best_info = {"objects": len(candidates[0]) if candidates else 0}
    return best_osu, best_info, best_idx
