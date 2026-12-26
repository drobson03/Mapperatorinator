"""Reconstruct exact osu! slider curves & export Placement DiT predictions to .osu / .osz."""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import zipfile

import numpy as np

from mappu.beatmap.rosu_blood import blood_reconstruct_slider_anchors
from mappu.inference.postprocessor import Postprocessor
from mappu.inference.slider_path import SliderPath
from mappu.placement.schema import (
    MIN_SLIDER_SCALE_PX,
    OBJ_CIRCLE,
    OBJ_SLIDER,
    PLAYFIELD_H,
    PLAYFIELD_W,
    PlacementBeatmap,
    denormalize_head_xy,
)

# Soft interior margin so exported circles and slider paths stay cleanly inside [0..512, 0..384]
_HEAD_MARGIN_X = 8.0
_HEAD_MARGIN_Y = 8.0
_CTRL_MARGIN = 4.0
_LINEAR_DEVIATION_PX = 2.5


def _clamp_head(x: float, y: float) -> tuple[float, float]:
    return (
        float(np.clip(x, _HEAD_MARGIN_X, PLAYFIELD_W - _HEAD_MARGIN_X)),
        float(np.clip(y, _HEAD_MARGIN_Y, PLAYFIELD_H - _HEAD_MARGIN_Y)),
    )


def _solve_cubic_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Exact cubic Bezier control points (B0, B1, B2, B3) interpolating p(0), p(1/3), p(2/3), p(1)."""
    b0 = p0
    b3 = p3
    b1 = (-5.0 * p0 + 18.0 * p1 - 9.0 * p2 + 2.0 * p3) / 6.0
    b2 = (2.0 * p0 - 9.0 * p1 + 18.0 * p2 - 5.0 * p3) / 6.0
    return np.stack([b0, b1, b2, b3], axis=0)


def _polyline_len(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=-1).sum())


def _is_nearly_linear(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> bool:
    chord = p3 - p0
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-3:
        return True
    unit = chord / chord_len
    for pt in (p1, p2):
        rel = pt - p0
        proj = float(np.dot(rel, unit))
        perp = float(np.linalg.norm(rel - proj * unit))
        if perp > _LINEAR_DEVIATION_PX or proj < -2.0 or proj > chord_len + 2.0:
            return False
    return True


def _clamp_ctrl_points(ctrl: np.ndarray) -> np.ndarray:
    out = ctrl.copy()
    out[:, 0] = np.clip(out[:, 0], _CTRL_MARGIN, PLAYFIELD_W - _CTRL_MARGIN)
    out[:, 1] = np.clip(out[:, 1], _CTRL_MARGIN, PLAYFIELD_H - _CTRL_MARGIN)
    return out


def reconstruct_slider_curve(
    head_xy: np.ndarray,
    u_vec: np.ndarray,
    pixel_length: float,
) -> tuple[str, list[tuple[int, int]]]:
    """Reconstruct valid osu! curve type ('L' or 'B') and integer anchor points [(x, y), ...].

    Guarantees:
    - Anchors stay inside the 512x384 playfield.
    - Curve arc length is at least ``pixel_length`` (so osu! never stretches/breaks the slider)
      and closely matches ``pixel_length``.
    """
    res = blood_reconstruct_slider_anchors(float(head_xy[0]), float(head_xy[1]), u_vec, float(pixel_length))
    if res is not None:
        return res
    hx, hy = _clamp_head(float(head_xy[0]), float(head_xy[1]))
    p0 = np.array([hx, hy], dtype=np.float64)
    length = max(1.0, float(pixel_length))
    scale = max(length, MIN_SLIDER_SCALE_PX)

    u = np.asarray(u_vec, dtype=np.float64).reshape(3, 2)
    p1 = p0 + scale * u[0]
    p2 = p0 + scale * u[1]
    p3 = p0 + scale * u[2]

    # Guard against degenerate zero-displacement predictions
    if float(np.linalg.norm(p3 - p0)) < 2.0 and _polyline_len(np.stack([p0, p1, p2, p3])) < 4.0:
        # Aim toward playfield center so we stay comfortably in-bounds
        center = np.array([PLAYFIELD_W * 0.5, PLAYFIELD_H * 0.5], dtype=np.float64)
        direction = center - p0
        nrm = float(np.linalg.norm(direction))
        direction = direction / nrm if nrm > 1e-3 else np.array([1.0, 0.0], dtype=np.float64)
        end_pt = _clamp_ctrl_points(np.stack([p0, p0 + direction * length]))[1]
        return "L", [(int(round(end_pt[0])), int(round(end_pt[1])))]

    if _is_nearly_linear(p0, p1, p2, p3):
        direction = p3 - p0
        nrm = float(np.linalg.norm(direction))
        if nrm < 1e-3:
            direction = np.array([1.0, 0.0], dtype=np.float64)
        else:
            direction = direction / nrm
        end_pt = p0 + direction * length
        # If straight extension leaves playfield, flip toward interior along whichever axis overflows
        if end_pt[0] < _CTRL_MARGIN or end_pt[0] > PLAYFIELD_W - _CTRL_MARGIN:
            direction[0] = -direction[0]
        if end_pt[1] < _CTRL_MARGIN or end_pt[1] > PLAYFIELD_H - _CTRL_MARGIN:
            direction[1] = -direction[1]
        end_pt = _clamp_ctrl_points(np.stack([p0, p0 + direction * length]))[1]
        if float(np.linalg.norm(end_pt - p0)) < 1.0:
            end_pt = p0 + np.array([1.0, 0.0]) * min(length, 8.0)
        return "L", [(int(round(end_pt[0])), int(round(end_pt[1])))]

    ctrl = _solve_cubic_bezier(p0, p1, p2, p3)
    # If cubic interpolation overshoots heavily (sharp hairpin / red-anchor bend), fall back directly to (p0, p1, p2, p3)
    max_dev = float(np.max(np.linalg.norm(ctrl[1:3] - p0, axis=-1)))
    if not np.all(np.isfinite(ctrl)) or max_dev > max(1.6 * length, 240.0):
        ctrl = np.stack([p0, p1, p2, p3], axis=0)

    # Rescale relative to p0 so exact osu! Bezier arc length matches pixel_length
    rel = ctrl - p0
    try:
        sp = SliderPath("Bezier", ctrl.astype(np.float32), None)
        cur_len = float(sp.get_distance())
    except Exception:
        cur_len = _polyline_len(ctrl)
    if cur_len > 1e-3:
        ratio = float(np.clip(length / cur_len, 0.25, 4.0))
        ctrl = p0 + rel * ratio

    ctrl = _clamp_ctrl_points(ctrl)
    anchors = [(int(round(pt[0])), int(round(pt[1]))) for pt in ctrl[1:]]
    # Remove consecutive duplicate anchors that would accidentally create a red-anchor corner
    cleaned: list[tuple[int, int]] = []
    prev = (int(round(p0[0])), int(round(p0[1])))
    for pt in anchors:
        if pt != prev:
            cleaned.append(pt)
            prev = pt
    if not cleaned:
        fallback = (int(round(np.clip(p0[0] + min(length, 16.0), _CTRL_MARGIN, PLAYFIELD_W - _CTRL_MARGIN))), int(round(p0[1])))
        return "L", [fallback]
    if len(cleaned) == 1:
        return "L", cleaned
    return "B", cleaned


def _smooth_moving_streams(
    heads_px: np.ndarray,
    time_ms: np.ndarray,
    obj_type: np.ndarray,
    *,
    stream_dt_ms: float = 130.0,
    stack_radius_px: float = 16.0,
    smooth_iters: int = 2,
    smooth_alpha: float = 0.35,
) -> np.ndarray:
    """Clean high-frequency diffusion jitter inside contiguous fast 1/4 circle streams/bursts.

    - If a fast circle run (L >= 2) stays inside `stack_radius_px` (an intended stacked burst),
      align every note cleanly onto the first note so osu!'s native stack leniency renders a
      crisp, in-order direct stack.
    - If a fast circle run (L >= 3) is a moving stream/burst, keep the exact start & end anchors,
      gently relax interior diffusion jitter (eliminating backward 180-deg kinks and <18 px clumps)
      without shrinking curved stream arcs, and resample at uniform arc-length spacing.
    """
    out = heads_px.copy()
    n = len(out)
    i = 0
    while i < n:
        if int(obj_type[i]) != OBJ_CIRCLE:
            i += 1
            continue
        j = i + 1
        while j < n and int(obj_type[j]) == OBJ_CIRCLE and 0.0 < float(time_ms[j] - time_ms[j - 1]) <= stream_dt_ms:
            j += 1
        run_len = j - i
        if run_len >= 2:
            pts = out[i:j].astype(np.float64).copy()
            max_disp = float(np.max(np.linalg.norm(pts - pts[0], axis=-1)))
            if max_disp <= stack_radius_px:
                hx, hy = _clamp_head(float(pts[0, 0]), float(pts[0, 1]))
                out[i:j, 0] = float(int(round(hx)))
                out[i:j, 1] = float(int(round(hy)))
            elif run_len >= 3:
                orig_segs = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
                orig_med_step = float(np.median(orig_segs))
                sm = pts.copy()
                for _ in range(smooth_iters):
                    nxt = sm.copy()
                    for k in range(1, run_len - 1):
                        mid = 0.5 * (sm[k - 1] + sm[k + 1])
                        nxt[k] = (1.0 - smooth_alpha) * sm[k] + smooth_alpha * mid
                    sm = nxt

                # Prevent Laplacian smoothing from shrinking curved arcs inward
                segs = np.linalg.norm(np.diff(sm, axis=0), axis=-1)
                total_len = float(segs.sum())
                target_min_len = min(max(orig_med_step, 22.0), 38.0) * float(run_len - 1)
                if 12.0 <= total_len < target_min_len:
                    chord_mid = 0.5 * (sm[0] + sm[-1])
                    dev = sm[1:-1] - chord_mid
                    dev_norm = float(np.linalg.norm(dev, axis=-1).max())
                    if dev_norm > 4.0:
                        boost = min(1.5, target_min_len / max(total_len, 1e-3))
                        sm[1:-1] = chord_mid + dev * boost
                        segs = np.linalg.norm(np.diff(sm, axis=0), axis=-1)
                        total_len = float(segs.sum())

                cum = np.concatenate([[0.0], np.cumsum(segs)])
                if total_len >= 12.0:
                    target_s = np.linspace(0.0, total_len, run_len)
                    resamp = np.empty_like(sm)
                    resamp[0] = sm[0]
                    resamp[-1] = sm[-1]
                    for k in range(1, run_len - 1):
                        s = float(target_s[k])
                        idx = int(np.searchsorted(cum, s, side="right")) - 1
                        idx = max(0, min(run_len - 2, idx))
                        seg_l = max(1e-6, float(cum[idx + 1] - cum[idx]))
                        frac = (s - float(cum[idx])) / seg_l
                        resamp[k] = sm[idx] + frac * (sm[idx + 1] - sm[idx])
                    for k in range(run_len):
                        cx, cy = _clamp_head(float(resamp[k, 0]), float(resamp[k, 1]))
                        out[i + k, 0] = float(int(round(cx)))
                        out[i + k, 1] = float(int(round(cy)))
        i = j
    return out


def _snap_near_stacks(
    heads_px: np.ndarray,
    time_ms: np.ndarray,
    obj_type: np.ndarray,
    *,
    snap_px: float = 5.0,
    non_stream_snap_px: float = 14.0,
    stream_dt_ms: float = 145.0,
    max_dt_ms: float = 1000.0,
) -> np.ndarray:
    """Snap near-overlapping heads to exact integer (x, y) so osu!'s native stack leniency
    renders clean, in-order direct stacks.

    In ranked osu! maps, non-stream notes (dt_prev > 145 ms) almost never sit 3-14 px apart
    (human rate ~0.1/map) — anything in that dead zone is an intended direct stack.
    Fast stream/burst notes (dt_prev <= 145 ms) MUST NEVER snap backward onto earlier notes
    (i-2, i-3, ... whose gap > 145 ms would otherwise trigger non_stream_snap_px and create
    180-deg ping-pong blobs!); inside streams we only snap an exact consecutive stack (i-1)
    within <= snap_px.
    """
    out = heads_px.copy()
    recent: list[tuple[int, float, float, float]] = []  # (idx, time_ms, x, y)
    prev_t: float | None = None
    for i in range(len(out)):
        if int(obj_type[i]) not in (OBJ_CIRCLE, OBJ_SLIDER):
            prev_t = None
            continue
        t = float(time_ms[i])
        dt_prev = (t - prev_t) if prev_t is not None else 9999.0
        in_fast_stream = dt_prev <= stream_dt_ms
        hx, hy = _clamp_head(float(out[i, 0]), float(out[i, 1]))
        recent = [r for r in recent if (t - r[1]) <= max_dt_ms]
        snapped_xy = None
        if in_fast_stream:
            # Inside a 1/4 stream/burst: only allow direct consecutive stack (i-1) within snap_px
            if recent and recent[-1][0] == i - 1:
                _ri, _rt, rx, ry = recent[-1]
                if math.hypot(hx - rx, hy - ry) <= snap_px:
                    snapped_xy = (rx, ry)
        else:
            for _ri, rt, rx, ry in reversed(recent):
                dt = t - rt
                thresh = non_stream_snap_px if dt > stream_dt_ms else snap_px
                if math.hypot(hx - rx, hy - ry) <= thresh:
                    snapped_xy = (rx, ry)
                    break
        if snapped_xy is not None:
            hx, hy = snapped_xy
        else:
            hx, hy = float(int(round(hx))), float(int(round(hy)))
        out[i, 0] = hx
        out[i, 1] = hy
        recent.append((i, t, hx, hy))
        prev_t = t
    return out


def replace_osu_hit_objects(
    source_osu_text: str,
    target_pred: np.ndarray,
    placement_map: PlacementBeatmap,
    *,
    version_suffix: str | None = None,
    creator_override: str | None = None,
    audio_filename_override: str | None = None,
    smooth_streams: bool = True,
    snap_near_stacks: bool = True,
    stack_snap_px: float = 5.0,
) -> str:
    """Replace only the 2D positions and slider curves of a source .osu file with Placement DiT predictions.

    Preserves all metadata, timing points, kiai/SV greenlines, breaks, hitsounds,
    slider repeats, exact pixel lengths, and combo flags from the source .osu!
    """
    lines = source_osu_text.replace("\r\n", "\n").split("\n")
    out_lines: list[str] = []
    section = ""
    ho_lines: list[str] = []

    # Collect hit object lines first so we can sort/match identically to extract_placement_beatmap
    raw_ho_entries: list[tuple[float, int, str]] = []
    in_ho = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_ho = stripped == "[HitObjects]"
            continue
        if in_ho and stripped and not stripped.startswith("//"):
            parts = stripped.split(",")
            if len(parts) >= 4:
                try:
                    t = float(parts[2])
                except ValueError:
                    t = 0.0
                raw_ho_entries.append((t, len(raw_ho_entries), stripped))

    # Match the exact stable time sort used by extract_placement_beatmap
    order = sorted(range(len(raw_ho_entries)), key=lambda i: raw_ho_entries[i][0])
    n_pred = min(len(target_pred), placement_map.n_objects, len(order))
    heads_px = denormalize_head_xy(np.asarray(target_pred[:n_pred, 0:2], dtype=np.float32))
    if smooth_streams and n_pred > 2:
        heads_px = _smooth_moving_streams(
            heads_px,
            placement_map.time_ms[:n_pred],
            placement_map.obj_type[:n_pred],
        )
    if snap_near_stacks and n_pred > 1:
        heads_px = _snap_near_stacks(
            heads_px,
            placement_map.time_ms[:n_pred],
            placement_map.obj_type[:n_pred],
            snap_px=stack_snap_px,
        )

    replaced_by_orig_idx: dict[int, str] = {}
    for pred_i in range(n_pred):
        orig_i = order[pred_i]
        orig_line = raw_ho_entries[orig_i][2]
        parts = orig_line.split(",")
        obj_t = int(placement_map.obj_type[pred_i])
        hx, hy = _clamp_head(float(heads_px[pred_i, 0]), float(heads_px[pred_i, 1]))

        if obj_t == OBJ_CIRCLE:
            parts[0] = str(int(round(hx)))
            parts[1] = str(int(round(hy)))
            replaced_by_orig_idx[orig_i] = ",".join(parts)
        elif obj_t == OBJ_SLIDER:
            px_len = float(placement_map.pixel_length[pred_i])
            if len(parts) >= 8:
                try:
                    px_len = max(1.0, float(parts[7]))
                except ValueError:
                    pass
            ctype, anchors = reconstruct_slider_curve(
                np.array([hx, hy], dtype=np.float64),
                target_pred[pred_i, 2:8],
                px_len,
            )
            parts[0] = str(int(round(hx)))
            parts[1] = str(int(round(hy)))
            if len(parts) >= 6:
                anchor_str = "|".join(f"{ax}:{ay}" for ax, ay in anchors)
                parts[5] = f"{ctype}|{anchor_str}"
            replaced_by_orig_idx[orig_i] = ",".join(parts)
        else:
            # Spinner stays centered
            parts[0] = "256"
            parts[1] = "192"
            replaced_by_orig_idx[orig_i] = ",".join(parts)

    # Rebuild full .osu text
    ho_counter = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped
            out_lines.append(line)
            continue

        if section == "[General]" and audio_filename_override and stripped.startswith("AudioFilename:"):
            out_lines.append(f"AudioFilename: {audio_filename_override}")
            continue
        if section == "[Metadata]":
            if version_suffix and stripped.startswith("Version:"):
                cur_ver = line.split(":", 1)[1].strip()
                out_lines.append(f"Version:{cur_ver} {version_suffix}".strip())
                continue
            if creator_override and stripped.startswith("Creator:"):
                out_lines.append(f"Creator:{creator_override}")
                continue
            if stripped.startswith("BeatmapID:"):
                out_lines.append("BeatmapID:0")
                continue

        if section == "[HitObjects]" and stripped and not stripped.startswith("//"):
            if ho_counter in replaced_by_orig_idx:
                out_lines.append(replaced_by_orig_idx[ho_counter])
            ho_counter += 1
            continue

        out_lines.append(line)

    return "\n".join(out_lines)


def _sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", name).strip()


def export_replaced_osz(
    source_osu_path: str | Path,
    audio_path: str | Path,
    target_pred: np.ndarray,
    placement_map: PlacementBeatmap,
    out_osz_path: str | Path,
    *,
    version_suffix: str = "(Placement DiT)",
    creator_override: str = "Mappu-DiT",
    zero_delay_ogg: bool = True,
    extra_files: list[Path] | None = None,
) -> tuple[Path, str]:
    """Export a Placement DiT re-placed beatmap as a ready-to-import .osz (with zero-delay .ogg)."""
    source_osu_path = Path(source_osu_path)
    audio_path = Path(audio_path)
    out_osz_path = Path(out_osz_path)
    out_osz_path.parent.mkdir(parents=True, exist_ok=True)

    source_text = source_osu_path.read_text(encoding="utf-8", errors="replace")

    arc_audio_name = audio_path.name
    audio_to_pack = audio_path
    tmp_ogg: Path | None = None
    if zero_delay_ogg and audio_path.is_file() and Postprocessor._mp3_has_priming_delay(str(audio_path)):
        tmp_ogg = out_osz_path.with_suffix(".tmp_audio.ogg")
        subprocess.check_call(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(audio_path),
                "-vn", "-c:a", "libvorbis", "-q:a", "7",
                str(tmp_ogg),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        audio_to_pack = tmp_ogg
        arc_audio_name = audio_path.with_suffix(".ogg").name

    osu_text = replace_osu_hit_objects(
        source_text,
        target_pred,
        placement_map,
        version_suffix=version_suffix,
        creator_override=creator_override,
        audio_filename_override=arc_audio_name,
    )

    osu_arc_name = _sanitize_filename(out_osz_path.stem) + ".osu"
    try:
        with zipfile.ZipFile(out_osz_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(osu_arc_name, osu_text.encode("utf-8"))
            if audio_to_pack.is_file():
                zf.write(audio_to_pack, arcname=arc_audio_name)
            for ef in (extra_files or []):
                if ef.is_file():
                    zf.write(ef, arcname=ef.name)
    finally:
        if tmp_ogg is not None and tmp_ogg.exists():
            tmp_ogg.unlink()

    return out_osz_path, osu_text
