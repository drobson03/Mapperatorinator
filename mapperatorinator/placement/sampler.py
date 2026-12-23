"""Heun ODE Rectified Flow sampler with Positive/Negative Style CFG, bounds projection, and Best-of-K selection."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
import torch

from mapperatorinator.beatmap.metrics import compute_beatmap_metrics
from mapperatorinator.placement.export import replace_osu_hit_objects
from mapperatorinator.placement.schema import (
    MIN_SLIDER_SCALE_PX,
    OBJ_SLIDER,
    OBJ_SPINNER,
    PLAYFIELD_H,
    PLAYFIELD_W,
    TARGET_DIM,
    PlacementBeatmap,
    denormalize_head_xy,
)
from mapperatorinator.placement.styles import (
    DEFAULT_NEG_TAGS,
    DEFAULT_POS_TAGS,
    TAG_DIM,
    encode_tag_names,
)


@dataclass
class PlacementAudit:
    stars: float
    aim: float
    speed: float
    pp: float
    teleports: int
    cross_screen_jumps: int
    fast_180_snaps: int
    oob_points: int
    overlap_1r_pct: float
    sloppy_stacks: int = 0
    stream_jitter_deg: float = 0.0
    score: float = 0.0


def audit_placement_prediction(
    target_pred: np.ndarray,
    pm: PlacementBeatmap,
    osu_text: str | None = None,
    *,
    target_sr: float | None = None,
) -> PlacementAudit:
    """Audit playability physics, stream smoothness, stack cleanliness, and exact rosu-pp Star Rating."""
    n = min(len(target_pred), pm.n_objects)
    heads = denormalize_head_xy(np.asarray(target_pred[:n, 0:2], dtype=np.float32))
    # When auditing an exported .osu string, measure geometry on the actual exported (snapped) heads
    if osu_text is not None:
        exp_heads = []
        in_ho = False
        for line in osu_text.splitlines():
            s = line.strip()
            if s.startswith("[") and s.endswith("]"):
                in_ho = s == "[HitObjects]"
                continue
            if in_ho and s and not s.startswith("//"):
                parts = s.split(",")
                if len(parts) >= 3:
                    try:
                        exp_heads.append((float(parts[2]), float(parts[0]), float(parts[1])))
                    except ValueError:
                        pass
        if len(exp_heads) >= n:
            exp_heads.sort(key=lambda r: r[0])
            heads = np.array([[r[1], r[2]] for r in exp_heads[:n]], dtype=np.float32)
    cs = float(pm.circle_size)
    radius = max(12.0, 54.4 - 4.48 * cs)
    sr_ref = float(target_sr if (target_sr is not None and target_sr > 0) else pm.target_sr)
    scale = max(0.6, min(1.8, sr_ref / 5.5))

    ends = heads.copy()
    oob_points = 0
    for i in range(n):
        if pm.obj_type[i] == OBJ_SPINNER:
            continue
        if heads[i, 0] < 0 or heads[i, 0] > PLAYFIELD_W or heads[i, 1] < 0 or heads[i, 1] > PLAYFIELD_H:
            oob_points += 1
        if pm.obj_type[i] == OBJ_SLIDER:
            sc = max(float(pm.pixel_length[i]), MIN_SLIDER_SCALE_PX)
            u = target_pred[i, 2:8].reshape(3, 2)
            for k in range(3):
                pt = heads[i] + sc * u[k]
                if pt[0] < -4 or pt[0] > PLAYFIELD_W + 4 or pt[1] < -4 or pt[1] > PLAYFIELD_H + 4:
                    oob_points += 1
            if int(pm.repeats[i]) % 2 == 1:
                ends[i] = heads[i] + sc * u[2]

    teleports = 0
    cross_screen = 0
    fast_snaps = 0
    overlaps = 0
    sloppy_stacks = 0
    pairs = 0
    stream_angles: list[float] = []
    prev_vec = None
    prev_dt = 9999.0
    for i in range(1, n):
        if pm.obj_type[i] == OBJ_SPINNER or pm.obj_type[i - 1] == OBJ_SPINNER:
            prev_vec = None
            prev_dt = 9999.0
            continue
        dt = float(pm.time_ms[i] - pm.end_time_ms[i - 1])
        vec = heads[i] - ends[i - 1]
        dist = float(np.linalg.norm(vec))
        head_dist = float(np.linalg.norm(heads[i] - heads[i - 1]))
        pairs += 1
        if dist < radius and dt <= 600.0:
            overlaps += 1
        # Off-center sloppy stack: close head overlap (3..18 px) that is NOT a direct stack and NOT a fast stream
        if dt > 145.0 and dt <= 750.0 and 3.0 < head_dist < 18.0:
            sloppy_stacks += 1
        if dt > 0.0:
            vel = dist / dt
            if pm.obj_type[i - 1] == OBJ_SLIDER and dt <= 115.0 and dist > 155.0 * scale:
                teleports += 1
            elif dt <= 115.0 and vel > 2.2 * scale:
                teleports += 1
            if dist > 330.0 * min(1.15, scale) and dt <= 240.0:
                cross_screen += 1
            if prev_vec is not None and dt <= 145.0 and dist > 12.0:
                pnorm = float(np.linalg.norm(prev_vec))
                if pnorm > 12.0:
                    cos_a = float(np.clip(np.dot(prev_vec, vec) / (pnorm * dist), -1.0, 1.0))
                    if prev_dt <= 145.0:
                        stream_angles.append(math.degrees(math.acos(cos_a)))
                    if dt <= 115.0 and dist > 20.0 and pnorm > 20.0 and cos_a < -0.866:
                        fast_snaps += 1
        prev_vec = vec if dist > 5.0 else None
        prev_dt = dt

    stars = aim = speed = pp = 0.0
    if osu_text is not None:
        m = compute_beatmap_metrics(content=osu_text, lazer=True, compute_speeds=False, include_strains=False)
        if m is not None:
            stars, aim, speed, pp = m.stars, m.aim, m.speed, m.pp

    ov_pct = 100.0 * overlaps / max(1, pairs)
    stream_jitter = float(np.mean(stream_angles)) if stream_angles else 0.0
    sr_err = abs(stars - sr_ref) if stars > 0.0 else 5.0
    # Lower is better
    score = (
        sr_err * 2.5
        + teleports * 1.5
        + cross_screen * 2.0
        + fast_snaps * 0.65
        + sloppy_stacks * 0.15
        + oob_points * 0.3
        + max(0.0, ov_pct - 16.0) * 0.12
        + max(0.0, stream_jitter - 35.0) * 0.08
    )
    return PlacementAudit(
        stars=stars,
        aim=aim,
        speed=speed,
        pp=pp,
        teleports=teleports,
        cross_screen_jumps=cross_screen,
        fast_180_snaps=fast_snaps,
        oob_points=oob_points,
        overlap_1r_pct=ov_pct,
        sloppy_stacks=sloppy_stacks,
        stream_jitter_deg=stream_jitter,
        score=score,
    )


def _project_clean_bounds(
    x: torch.Tensor,
    pixel_length: torch.Tensor,
    is_slider: torch.Tensor,
) -> torch.Tensor:
    """Softly pull clean-state heads and slider control points inside the 512x384 playfield."""
    out = x.clone()
    out[..., 0].clamp_(-0.96, 0.96)
    out[..., 1].clamp_(-0.95, 0.95)
    if is_slider.any():
        head_px = denormalize_head_xy(out[..., 0:2])
        scale = pixel_length.clamp(min=MIN_SLIDER_SCALE_PX).unsqueeze(-1)
        sl_mask = (is_slider > 0.5).unsqueeze(-1)
        for k_idx in (2, 4, 6):
            u_k = out[..., k_idx : k_idx + 2]
            pt = head_px + scale * u_k
            pt_clamped = torch.stack(
                [pt[..., 0].clamp(4.0, PLAYFIELD_W - 4.0), pt[..., 1].clamp(4.0, PLAYFIELD_H - 4.0)],
                dim=-1,
            )
            u_fixed = (pt_clamped - head_px) / scale
            out[..., k_idx : k_idx + 2] = torch.where(sl_mask, u_fixed, u_k)
    return out


@torch.no_grad()
def sample_placement_batch(
    model,
    pm: PlacementBeatmap,
    *,
    num_candidates: int = 4,
    num_steps: int = 25,
    cfg_scale: float = 1.75,
    audio_stems: np.ndarray | torch.Tensor | None = None,
    mapper_id: int = 0,
    pos_tags: Iterable[str] | np.ndarray | None = None,
    neg_tags: Iterable[str] | np.ndarray | None = None,
    project_bounds: bool = True,
    device: torch.device | str = "cuda",
    seed: int | None = None,
    use_bf16: bool = True,
) -> np.ndarray:
    """Sample K full-song 2D placement trajectories in one batched Heun ODE pass.

    Supports both standard CFG (``neg_tags=None``) and Positive/Negative style CFG
    (e.g. ``pos_tags=('style/clean', 'streams/flow aim')``, ``neg_tags=('style/messy', 'tech/antiflow')``).
    """
    dev = torch.device(device)
    model.eval()
    n = pm.n_objects
    k = max(1, int(num_candidates))

    obj_type = torch.from_numpy(pm.obj_type.astype(np.int64)).to(dev).unsqueeze(0).expand(k, n)
    obj_cond = torch.from_numpy(pm.obj_cond.astype(np.float32)).to(dev).unsqueeze(0).expand(k, n, -1)
    beat_pos = torch.from_numpy((pm.beat_pos - pm.beat_pos[0]).astype(np.float32)).to(dev).unsqueeze(0).expand(k, n)
    global_cond = torch.from_numpy(pm.global_cond.astype(np.float32)).to(dev).unsqueeze(0).expand(k, -1)
    mask = torch.ones((k, n), dtype=torch.bool, device=dev)
    pixel_length_t = torch.from_numpy(pm.pixel_length.astype(np.float32)).to(dev).unsqueeze(0).expand(k, n)
    is_slider_t = torch.from_numpy((pm.obj_type == OBJ_SLIDER).astype(np.float32)).to(dev).unsqueeze(0).expand(k, n)

    stems_t: torch.Tensor | None = None
    if audio_stems is not None and getattr(model.cfg, "audio_dim", 0) > 0:
        st = torch.as_tensor(audio_stems, dtype=torch.float32, device=dev)
        if st.ndim == 2:
            st = st.unsqueeze(0).expand(k, n, -1)
        stems_t = st

    use_mapper = getattr(model.cfg, "mapper_vocab_size", 0) > 0
    mapper_t = torch.full((k,), int(mapper_id), dtype=torch.long, device=dev) if use_mapper else None
    mapper_zero = torch.zeros((k,), dtype=torch.long, device=dev) if use_mapper else None

    use_tags = getattr(model.cfg, "tag_dim", 0) > 0
    pos_tag_t: torch.Tensor | None = None
    neg_tag_t: torch.Tensor | None = None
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
    x = torch.randn((k, n, TARGET_DIM), generator=gen, device=dev, dtype=torch.float32)

    amp_enabled = bool(use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    # Power-shifted ODE schedule concentrates more steps near t -> 1 for crisp 2-15 px stack & stream refinement
    u_lin = torch.linspace(0.0, 1.0, num_steps + 1, device=dev, dtype=torch.float32)
    ts = 1.0 - (1.0 - u_lin).pow(1.4)

    def _velocity(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((k,), t_val, device=dev, dtype=torch.float32)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if abs(cfg_scale - 1.0) > 1e-4:
                x2 = torch.cat([x_in, x_in], dim=0)
                t2 = torch.cat([t_vec, t_vec], dim=0)
                ot2 = torch.cat([obj_type, obj_type], dim=0)
                oc2 = torch.cat([obj_cond, obj_cond], dim=0)
                bp2 = torch.cat([beat_pos, beat_pos], dim=0)
                gc2 = torch.cat([global_cond, global_cond], dim=0)
                m2 = torch.cat([mask, mask], dim=0)
                st2 = torch.cat([stems_t, stems_t], dim=0) if stems_t is not None else None
                mid2 = torch.cat([mapper_t, mapper_zero], dim=0) if mapper_t is not None else None
                tag2 = torch.cat([pos_tag_t, neg_tag_t], dim=0) if pos_tag_t is not None else None
                cond_drop2 = torch.cat(
                    [torch.zeros(k, dtype=torch.bool, device=dev), torch.ones(k, dtype=torch.bool, device=dev)],
                    dim=0,
                )
                # Keep neg_tags active on the negative branch when requested; otherwise drop style too
                style_drop2 = torch.cat(
                    [
                        torch.zeros(k, dtype=torch.bool, device=dev),
                        torch.full((k,), not has_neg_tags, dtype=torch.bool, device=dev),
                    ],
                    dim=0,
                )
                v2 = model(
                    x2, t2, ot2, oc2, bp2, gc2,
                    mask=m2, audio_stems=st2, mapper_id=mid2, tag_vec=tag2,
                    cond_drop_mask=cond_drop2, style_drop_mask=style_drop2,
                )
                v_pos, v_neg = v2.chunk(2, dim=0)
                v = v_neg + cfg_scale * (v_pos - v_neg)
            else:
                v = model(
                    x_in, t_vec, obj_type, obj_cond, beat_pos, global_cond,
                    mask=mask, audio_stems=stems_t, mapper_id=mapper_t, tag_vec=pos_tag_t,
                )
        return v.float()

    # 2nd-order Heun ODE solver with optional final-step playfield projection
    for i in range(num_steps):
        t0 = float(ts[i].item())
        t1 = float(ts[i + 1].item())
        dt = t1 - t0
        v0 = _velocity(x, t0)
        x_euler = x + dt * v0
        if i + 1 < num_steps:
            v1 = _velocity(x_euler, t1)
            x = x + 0.5 * dt * (v0 + v1)
        else:
            x = x_euler
        if project_bounds and i >= num_steps - 3:
            # Blend cleanly toward in-bounds projection over the final 3 steps
            alpha = 0.35 if i < num_steps - 1 else 1.0
            x_proj = _project_clean_bounds(x, pixel_length_t, is_slider_t)
            x = (1.0 - alpha) * x + alpha * x_proj

    spinner_mask = torch.from_numpy(pm.obj_type == OBJ_SPINNER).to(dev)
    if spinner_mask.any():
        x[:, spinner_mask, :] = 0.0

    x[..., 0:2].clamp_(-1.0, 1.0)
    x[..., 2:8].clamp_(-1.35, 1.35)
    return x.cpu().numpy()


def sample_best_placement(
    model,
    pm: PlacementBeatmap,
    source_osu_text: str,
    *,
    num_candidates: int = 8,
    num_steps: int = 25,
    cfg_scale: float = 1.75,
    target_sr: float | None = None,
    audio_stems: np.ndarray | torch.Tensor | None = None,
    mapper_id: int = 0,
    pos_tags: Iterable[str] | np.ndarray | None = None,
    neg_tags: Iterable[str] | np.ndarray | None = None,
    device: torch.device | str = "cuda",
    seed: int | None = 42,
) -> tuple[np.ndarray, str, PlacementAudit, list[PlacementAudit]]:
    """Sample K full-song candidates and pick the best by rosu-pp SR accuracy + playability."""
    preds = sample_placement_batch(
        model,
        pm,
        num_candidates=num_candidates,
        num_steps=num_steps,
        cfg_scale=cfg_scale,
        audio_stems=audio_stems,
        mapper_id=mapper_id,
        pos_tags=pos_tags,
        neg_tags=neg_tags,
        device=device,
        seed=seed,
    )
    audits: list[PlacementAudit] = []
    osu_texts: list[str] = []
    best_i = 0
    for i in range(preds.shape[0]):
        osu_txt = replace_osu_hit_objects(source_osu_text, preds[i], pm)
        aud = audit_placement_prediction(preds[i], pm, osu_text=osu_txt, target_sr=target_sr)
        audits.append(aud)
        osu_texts.append(osu_txt)
        if aud.score < audits[best_i].score:
            best_i = i
    return preds[best_i], osu_texts[best_i], audits[best_i], audits
