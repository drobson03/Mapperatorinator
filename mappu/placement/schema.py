"""Canonical beatmap <-> continuous full-song tensor representation for Stage 2 Placement DiT."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from slider import Beatmap, Circle, Slider, Spinner

PLAYFIELD_W = 512.0
PLAYFIELD_H = 384.0

OBJ_CIRCLE = 0
OBJ_SLIDER = 1
OBJ_SPINNER = 2
NUM_OBJ_TYPES = 3

# Target vector per object:
#   [head_x_norm, head_y_norm, ux1, uy1, ux2, uy2, ux3, uy3]
# where head_x_norm = (x - 256) / 256, head_y_norm = (y - 192) / 192,
# and u_k = (curve(k/3) - head) / max(pixel_length, 16.0) for k = 1, 2, 3.
TARGET_DIM = 8
MIN_SLIDER_SCALE_PX = 16.0

OBJ_COND_DIM = 24
GLOBAL_COND_DIM = 9


def normalize_head_xy(xy: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Map playfield pixels [0..512, 0..384] -> [-1, 1]^2."""
    if isinstance(xy, torch.Tensor):
        center = xy.new_tensor([PLAYFIELD_W * 0.5, PLAYFIELD_H * 0.5])
        return (xy - center) / center
    arr = np.asarray(xy, dtype=np.float32)
    center = np.array([PLAYFIELD_W * 0.5, PLAYFIELD_H * 0.5], dtype=np.float32)
    return (arr - center) / center


def denormalize_head_xy(xy_norm: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Map [-1, 1]^2 -> playfield pixels [0..512, 0..384]."""
    if isinstance(xy_norm, torch.Tensor):
        center = xy_norm.new_tensor([PLAYFIELD_W * 0.5, PLAYFIELD_H * 0.5])
        return xy_norm * center + center
    arr = np.asarray(xy_norm, dtype=np.float32)
    center = np.array([PLAYFIELD_W * 0.5, PLAYFIELD_H * 0.5], dtype=np.float32)
    return arr * center + center


def compute_end_positions(
    x: torch.Tensor,
    pixel_length: torch.Tensor,
    is_slider: torch.Tensor,
    is_odd_repeat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (head_xy_px, end_xy_px) in playfield pixels for each object.

    For circles, spinners, and even-repeat sliders (which return to the head),
    ``end_xy_px == head_xy_px``. For odd-repeat sliders, ``end_xy_px`` is the
    slider tail ``head_xy_px + scale * u3``.
    """
    head_px = denormalize_head_xy(x[..., 0:2])
    scale = pixel_length.clamp(min=MIN_SLIDER_SCALE_PX).unsqueeze(-1)
    tail_px = head_px + scale * x[..., 6:8]
    use_tail = (is_slider > 0.5) & (is_odd_repeat > 0.5)
    end_px = torch.where(use_tail.unsqueeze(-1), tail_px, head_px)
    return head_px, end_px


@dataclass
class PlacementBeatmap:
    """Full-song rhythm/timing conditioning and continuous 2D placement targets."""

    # Per-object arrays (length N)
    obj_type: np.ndarray        # (N,) int64 in {0, 1, 2}
    obj_cond: np.ndarray        # (N, OBJ_COND_DIM) float32
    target: np.ndarray          # (N, TARGET_DIM) float32
    time_ms: np.ndarray         # (N,) float32
    end_time_ms: np.ndarray     # (N,) float32
    beat_pos: np.ndarray        # (N,) float32 continuous beat coordinate for Beat-Time RoPE
    pixel_length: np.ndarray    # (N,) float32 (0 for circles/spinners)
    repeats: np.ndarray         # (N,) int32 (1 for circles/spinners)
    new_combo: np.ndarray       # (N,) uint8
    dt_prev_tail_ms: np.ndarray # (N,) float32

    # Global conditioning & metadata
    global_cond: np.ndarray     # (GLOBAL_COND_DIM,) float32
    circle_size: float
    target_sr: float
    aim_sr: float
    speed_sr: float
    slider_multiplier: float
    beatmap_id: int = 0
    beatmap_set_id: int = 0
    audio_path: str = ""
    beatmap_path: str = ""

    @property
    def n_objects(self) -> int:
        return int(len(self.obj_type))


def _timing_state_at(
    t_ms: float,
    redlines: list[tuple[float, float, int]],
    all_tps: list[tuple[float, float, bool, bool]],
) -> tuple[float, int, float, float, float, float]:
    """Compute (beat_len_ms, meter, sv_mult, kiai, beat_frac, bar_frac, beat_pos) -> returns 6-tuple without meter."""
    # Find active redline (last redline with offset <= t_ms + 1 ms, else first)
    r_idx = 0
    for idx, (off, _mpb, _meter) in enumerate(redlines):
        if off <= t_ms + 1.0:
            r_idx = idx
        else:
            break
    r_off, beat_len, meter = redlines[r_idx]
    beat_len = max(10.0, float(beat_len))
    meter = max(1, int(meter))

    # Cumulative beat coordinate across redlines for smooth Beat-Time RoPE
    cum_beats = 0.0
    for idx in range(r_idx):
        o0, mpb0, _ = redlines[idx]
        o1 = redlines[idx + 1][0]
        cum_beats += max(0.0, o1 - o0) / max(10.0, mpb0)
    beats_in_section = (t_ms - r_off) / beat_len
    beat_pos = cum_beats + beats_in_section
    beat_frac = beats_in_section % 1.0
    bar_frac = (beats_in_section / float(meter)) % 1.0

    # Active inherited SV multiplier and kiai flag
    sv_mult = 1.0
    kiai = 0.0
    for off, val, is_uninherited, is_kiai in all_tps:
        if off <= t_ms + 1.0:
            kiai = 1.0 if is_kiai else 0.0
            if is_uninherited:
                sv_mult = 1.0
            else:
                # In slider lib, inherited ms_per_beat is negative: -100 / sv_mult
                if val < 0:
                    sv_mult = float(np.clip(-100.0 / val, 0.1, 10.0))
        else:
            break

    return beat_len, sv_mult, kiai, beat_frac, bar_frac, beat_pos


def _extract_timing_tables(beatmap: Beatmap) -> tuple[list[tuple[float, float, int]], list[tuple[float, float, bool, bool]]]:
    redlines: list[tuple[float, float, int]] = []
    all_tps: list[tuple[float, float, bool, bool]] = []
    for tp in beatmap.timing_points:
        off = float(tp.offset.total_seconds() * 1000.0)
        is_uninherited = tp.parent is None and tp.ms_per_beat is not None and tp.ms_per_beat > 0
        is_kiai = bool(getattr(tp, "kiai_mode", False))
        mpb = float(tp.ms_per_beat) if tp.ms_per_beat is not None else 500.0
        all_tps.append((off, mpb, is_uninherited, is_kiai))
        if is_uninherited:
            meter = int(getattr(tp, "meter", 4) or 4)
            redlines.append((off, mpb, max(1, meter)))
    if not redlines:
        redlines.append((0.0, 500.0, 4))
    redlines.sort(key=lambda x: x[0])
    all_tps.sort(key=lambda x: x[0])
    return redlines, all_tps


def _sample_slider_points(ho: Slider) -> tuple[float, float, np.ndarray]:
    """Sample slider head and 3 arc-length positions at s = 1/3, 2/3, 1.0."""
    hx = float(ho.position.x)
    hy = float(ho.position.y)
    length = float(getattr(ho, "length", 0.0) or 0.0)
    scale = max(length, MIN_SLIDER_SCALE_PX)
    u = np.zeros((3, 2), dtype=np.float32)
    curve = getattr(ho, "curve", None)
    if curve is not None:
        for k, frac in enumerate((1.0 / 3.0, 2.0 / 3.0, 1.0)):
            try:
                pt = curve(frac)
                dx = float(pt.x) - hx
                dy = float(pt.y) - hy
                if math.isfinite(dx) and math.isfinite(dy):
                    u[k, 0] = np.clip(dx / scale, -1.5, 1.5)
                    u[k, 1] = np.clip(dy / scale, -1.5, 1.5)
            except Exception:
                pass
    return hx, hy, u.reshape(-1)


def build_global_cond(
    *,
    target_sr: float,
    aim_sr: float = 0.0,
    speed_sr: float = 0.0,
    circle_size: float = 4.0,
    approach_rate: float = 9.0,
    overall_difficulty: float = 8.0,
    slider_multiplier: float = 1.4,
    year: float = 2022.0,
    has_aim_speed: bool = True,
) -> np.ndarray:
    """Build normalized global map conditioning vector of length GLOBAL_COND_DIM."""
    use_as = bool(has_aim_speed and aim_sr > 0.0 and speed_sr > 0.0)
    return np.array(
        [
            (float(target_sr) - 5.0) / 2.5,
            ((float(aim_sr) - 2.5) / 1.5) if use_as else 0.0,
            ((float(speed_sr) - 2.5) / 1.5) if use_as else 0.0,
            (float(circle_size) - 4.0) / 2.0,
            (float(approach_rate) - 9.0) / 2.0,
            (float(overall_difficulty) - 8.0) / 2.0,
            (float(slider_multiplier) - 1.4) / 0.8,
            (float(year) - 2020.0) / 5.0,
            1.0 if use_as else 0.0,
        ],
        dtype=np.float32,
    )


def extract_placement_beatmap(
    beatmap: Beatmap | str | Path,
    *,
    target_sr: float | None = None,
    aim_sr: float = 0.0,
    speed_sr: float = 0.0,
    year: float = 2022.0,
    beatmap_id: int = 0,
    beatmap_set_id: int = 0,
    audio_path: str = "",
    beatmap_path: str = "",
    max_objects: int | None = None,
) -> PlacementBeatmap | None:
    """Extract a full-song PlacementBeatmap from a slider.Beatmap or .osu path."""
    if isinstance(beatmap, (str, Path)):
        beatmap_path = beatmap_path or str(beatmap)
        bm = Beatmap.from_path(str(beatmap))
    else:
        bm = beatmap

    if int(getattr(bm, "mode", 0)) != 0:
        return None

    raw_objs = bm.hit_objects(stacking=False)
    if not raw_objs or len(raw_objs) < 4:
        return None

    # Sort by start time while preserving order on ties
    raw_objs = sorted(raw_objs, key=lambda o: o.time.total_seconds())
    if max_objects is not None and len(raw_objs) > max_objects:
        raw_objs = raw_objs[:max_objects]

    n = len(raw_objs)
    redlines, all_tps = _extract_timing_tables(bm)
    base_sv = float(getattr(bm, "slider_multiplier", 1.4) or 1.4)

    obj_type = np.zeros(n, dtype=np.int64)
    time_ms = np.zeros(n, dtype=np.float32)
    end_time_ms = np.zeros(n, dtype=np.float32)
    beat_pos = np.zeros(n, dtype=np.float32)
    pixel_length = np.zeros(n, dtype=np.float32)
    repeats = np.ones(n, dtype=np.int32)
    new_combo = np.zeros(n, dtype=np.uint8)
    target = np.zeros((n, TARGET_DIM), dtype=np.float32)

    beat_lens = np.zeros(n, dtype=np.float32)
    eff_svs = np.zeros(n, dtype=np.float32)
    kiais = np.zeros(n, dtype=np.float32)
    beat_fracs = np.zeros(n, dtype=np.float32)
    bar_fracs = np.zeros(n, dtype=np.float32)

    for i, ho in enumerate(raw_objs):
        t0 = float(ho.time.total_seconds() * 1000.0)
        time_ms[i] = t0
        new_combo[i] = 1 if bool(getattr(ho, "new_combo", False)) else 0
        beat_len, sv_mult, kiai, b_frac, bar_frac, b_pos = _timing_state_at(t0, redlines, all_tps)
        beat_lens[i] = beat_len
        eff_svs[i] = base_sv * sv_mult
        kiais[i] = kiai
        beat_fracs[i] = b_frac
        bar_fracs[i] = bar_frac
        beat_pos[i] = b_pos

        if isinstance(ho, Circle):
            obj_type[i] = OBJ_CIRCLE
            end_time_ms[i] = t0
            hx = float(np.clip(ho.position.x, -64.0, PLAYFIELD_W + 64.0))
            hy = float(np.clip(ho.position.y, -64.0, PLAYFIELD_H + 64.0))
            target[i, 0] = (hx - PLAYFIELD_W * 0.5) / (PLAYFIELD_W * 0.5)
            target[i, 1] = (hy - PLAYFIELD_H * 0.5) / (PLAYFIELD_H * 0.5)
        elif isinstance(ho, Slider):
            obj_type[i] = OBJ_SLIDER
            rep = max(1, int(getattr(ho, "repeat", 1) or 1))
            repeats[i] = rep
            length = max(1.0, float(getattr(ho, "length", 0.0) or 0.0))
            pixel_length[i] = length
            end_t = getattr(ho, "end_time", None)
            if end_t is not None:
                t1 = float(end_t.total_seconds() * 1000.0)
            else:
                t1 = t0 + (length / max(1e-3, 100.0 * eff_svs[i])) * beat_len * rep
            end_time_ms[i] = max(t0, t1)
            hx, hy, u_vec = _sample_slider_points(ho)
            hx = float(np.clip(hx, -64.0, PLAYFIELD_W + 64.0))
            hy = float(np.clip(hy, -64.0, PLAYFIELD_H + 64.0))
            target[i, 0] = (hx - PLAYFIELD_W * 0.5) / (PLAYFIELD_W * 0.5)
            target[i, 1] = (hy - PLAYFIELD_H * 0.5) / (PLAYFIELD_H * 0.5)
            target[i, 2:8] = u_vec
        else:  # Spinner
            obj_type[i] = OBJ_SPINNER
            end_t = getattr(ho, "end_time", None)
            t1 = float(end_t.total_seconds() * 1000.0) if end_t is not None else t0 + 1000.0
            end_time_ms[i] = max(t0, t1)
            target[i, 0] = 0.0
            target[i, 1] = 0.0

    # Relative timing features (including exact previous-slider-tail recovery gap)
    dt_prev_head = np.zeros(n, dtype=np.float32)
    dt_prev_tail = np.zeros(n, dtype=np.float32)
    dt_next_head = np.zeros(n, dtype=np.float32)
    if n > 1:
        dt_prev_head[1:] = np.maximum(0.0, time_ms[1:] - time_ms[:-1])
        dt_prev_tail[1:] = np.maximum(0.0, time_ms[1:] - end_time_ms[:-1])
        dt_next_head[:-1] = np.maximum(0.0, time_ms[1:] - end_time_ms[:-1])
    dt_prev_head[0] = 1000.0
    dt_prev_tail[0] = 1000.0
    dt_next_head[-1] = 1000.0

    duration_ms = np.maximum(0.0, end_time_ms - time_ms)
    combo_idx = np.zeros(n, dtype=np.float32)
    c = 0
    for i in range(n):
        if i == 0 or new_combo[i]:
            c = 0
        else:
            c += 1
        combo_idx[i] = float(c)

    song_span = max(1.0, float(end_time_ms[-1] - time_ms[0]))
    song_progress = np.clip((time_ms - time_ms[0]) / song_span, 0.0, 1.0)
    bpm = 60000.0 / np.maximum(10.0, beat_lens)
    is_slider = (obj_type == OBJ_SLIDER).astype(np.float32)
    is_circle = (obj_type == OBJ_CIRCLE).astype(np.float32)
    is_odd_repeat = ((obj_type == OBJ_SLIDER) & ((repeats % 2) == 1)).astype(np.float32)

    obj_cond = np.stack(
        [
            np.log1p(dt_prev_head / 100.0),
            np.log1p(dt_prev_tail / 100.0),
            np.log1p(dt_next_head / 100.0),
            np.clip(dt_prev_tail / beat_lens, 0.0, 8.0) / 4.0,
            np.clip(dt_next_head / beat_lens, 0.0, 8.0) / 4.0,
            np.log1p(duration_ms / 100.0),
            np.clip(duration_ms / beat_lens, 0.0, 8.0) / 4.0,
            np.clip(pixel_length / PLAYFIELD_W, 0.0, 4.0),
            np.log1p(np.maximum(0, repeats - 1).astype(np.float32)),
            is_odd_repeat,
            new_combo.astype(np.float32),
            np.log1p(combo_idx) / 3.0,
            np.sin(2.0 * math.pi * beat_fracs),
            np.cos(2.0 * math.pi * beat_fracs),
            np.sin(2.0 * math.pi * bar_fracs),
            np.cos(2.0 * math.pi * bar_fracs),
            (np.clip(bpm, 40.0, 360.0) - 160.0) / 80.0,
            np.log(np.clip(eff_svs, 0.25, 4.0)),
            kiais,
            song_progress,
            ((dt_prev_tail > 0.0) & (dt_prev_tail <= 115.0)).astype(np.float32),
            ((dt_next_head > 0.0) & (dt_next_head <= 115.0)).astype(np.float32),
            is_circle,
            is_slider,
        ],
        axis=-1,
    ).astype(np.float32)

    if not np.all(np.isfinite(obj_cond)) or not np.all(np.isfinite(target)):
        return None

    sr_val = float(target_sr) if (target_sr is not None and math.isfinite(target_sr) and target_sr > 0.0) else 5.0
    cs = float(getattr(bm, "circle_size", 4.0) or 4.0)
    ar = float(getattr(bm, "approach_rate", 9.0) or 9.0)
    od = float(getattr(bm, "overall_difficulty", 8.0) or 8.0)
    g_cond = build_global_cond(
        target_sr=sr_val,
        aim_sr=aim_sr,
        speed_sr=speed_sr,
        circle_size=cs,
        approach_rate=ar,
        overall_difficulty=od,
        slider_multiplier=base_sv,
        year=year,
        has_aim_speed=(aim_sr > 0.0 and speed_sr > 0.0),
    )

    return PlacementBeatmap(
        obj_type=obj_type,
        obj_cond=obj_cond,
        target=target,
        time_ms=time_ms,
        end_time_ms=end_time_ms,
        beat_pos=beat_pos,
        pixel_length=pixel_length,
        repeats=repeats,
        new_combo=new_combo,
        dt_prev_tail_ms=dt_prev_tail,
        global_cond=g_cond,
        circle_size=cs,
        target_sr=sr_val,
        aim_sr=float(aim_sr),
        speed_sr=float(speed_sr),
        slider_multiplier=base_sv,
        beatmap_id=int(beatmap_id),
        beatmap_set_id=int(beatmap_set_id),
        audio_path=str(audio_path),
        beatmap_path=str(beatmap_path),
    )


def apply_flip_augmentation(
    target: np.ndarray | torch.Tensor,
    flip_h: bool,
    flip_v: bool,
) -> np.ndarray | torch.Tensor:
    """Exact horizontal/vertical playfield reflection for normalized targets (N, 8)."""
    if not flip_h and not flip_v:
        return target
    out = target.clone() if isinstance(target, torch.Tensor) else target.copy()
    if flip_h:
        out[..., 0::2] = -out[..., 0::2]
    if flip_v:
        out[..., 1::2] = -out[..., 1::2]
    return out
