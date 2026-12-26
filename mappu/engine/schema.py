"""Lossless Beat-Grid + Polar-Flow event codec, physical cursor state, and .osu exporter for Mappu."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from slider import Beatmap, Circle, Slider, Spinner

from mappu.beatmap.rosu_blood import (
    blood_advance_slider_cursor,
    blood_decode_slider_curve,
    blood_encode_cursor_state,
    blood_valid_polar_masks,
    blood_valid_slider_exit_mask,
)
from mappu.placement.export import reconstruct_slider_curve
from mappu.placement.schema import (
    GLOBAL_COND_DIM,
    MIN_SLIDER_SCALE_PX,
    OBJ_CIRCLE,
    OBJ_SLIDER,
    OBJ_SPINNER,
    PLAYFIELD_H,
    PLAYFIELD_W,
    _extract_timing_tables,
    build_global_cond,
    denormalize_head_xy,
    extract_placement_beatmap,
)
from mappu.rhythm.grid import (
    GRID_COND_DIM,
    SLOTS_PER_BEAT,
    build_beat_grid_from_redlines,
)

# ---------------------------------------------------------------------------
# Vocabulary sizes & quantization tables (empirically calibrated on original/)
# ---------------------------------------------------------------------------

DELTA_MAX_GAP = 95       # 0..95 exact 1/12-beat grid ticks (0..~8 beats; covers 99.86% of gaps)
DELTA_SKIP_48 = 96       # Advance cursor +48 slots (4 beats) without placing an object (breaks/intros)
DELTA_EOS = 97           # End of beatmap
DELTA_VOCAB = 98

# Combined object type (0=circle, 1=slider, 2=spinner) x new_combo (0, 1)
TYPE_NC_VOCAB = 6

# Slider span slots per repeat (1..48; 0 = N/A for circles); for spinners: ceil(dur_slots / 4) clamped 1..48
SPAN_VOCAB = 49
REPEAT_VOCAB = 8         # 0..7 -> repeats = 1..8

# Human-friendly slider velocity multipliers (25 bins, bin 12 = exact 1.00x)
SV_TABLE = np.array(
    [
        0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
        1.00,
        1.05, 1.10, 1.15, 1.20, 1.25, 1.33, 1.40, 1.50, 1.65, 1.80, 2.10, 2.50,
    ],
    dtype=np.float32,
)
SV_VOCAB = int(len(SV_TABLE))  # 25
SV_DEFAULT_BIN = 12            # 1.00x

# Polar tail-to-head distance bins:
#   bin 0 = EXACT STACK (0.0 px; 9.18% of all ranked transitions)
#   bins 1..95 = smooth power grid [5.0 .. 460.0 px] (~2.1 px res at streams, ~4.5 px at jumps)
DIST_VOCAB = 96
EXACT_STACK_THRESH_PX = 2.0
_dist_t = np.linspace(0.0, 1.0, DIST_VOCAB - 1, dtype=np.float64)
DIST_BIN_CENTERS = np.concatenate(
    [np.array([0.0], dtype=np.float64), 5.0 + 455.0 * (_dist_t ** 1.45)]
).astype(np.float32)
_dist_widths = np.zeros(DIST_VOCAB, dtype=np.float32)
_dist_widths[1:-1] = 0.5 * (DIST_BIN_CENTERS[2:] - DIST_BIN_CENTERS[:-2])
_dist_widths[1] = DIST_BIN_CENTERS[2] - DIST_BIN_CENTERS[1]
_dist_widths[-1] = DIST_BIN_CENTERS[-1] - DIST_BIN_CENTERS[-2]
DIST_BIN_WIDTHS = _dist_widths

# Polar relative turn angle & slider exit angle: 72 bins = 5.0 deg resolution over [-pi, pi)
# Bin 36 = exact 0.0 rad (straight ahead along incoming flow)
ANGLE_VOCAB = 72
SLIDER_EXIT_VOCAB = 72
ANGLE_BIN_STEP = float(2.0 * math.pi / ANGLE_VOCAB)
ANGLE_BIN_CENTERS = (
    (np.arange(ANGLE_VOCAB, dtype=np.float64) - (ANGLE_VOCAB // 2)) * ANGLE_BIN_STEP
).astype(np.float32)

# Multimodal discrete slider curve bins in chord-normalized frame
CHORD_RATIO_VOCAB = 25
CHORD_RATIO_CENTERS = np.linspace(0.16, 1.00, CHORD_RATIO_VOCAB, dtype=np.float32)  # bin 24 = 1.00 linear
C_ALONG_VOCAB = 21
C1_ALONG_CENTERS = np.linspace(-0.10, 0.90, C_ALONG_VOCAB, dtype=np.float32)        # centered near 1/3
C2_ALONG_CENTERS = np.linspace(0.10, 1.10, C_ALONG_VOCAB, dtype=np.float32)         # centered near 2/3
C_PERP_VOCAB = 33
C_PERP_CENTERS = np.linspace(-0.80, 0.80, C_PERP_VOCAB, dtype=np.float32)           # bin 16 = exact 0.00 linear
C_PERP_ZERO_BIN = C_PERP_VOCAB // 2  # 16

# Musical lookahead strip offsets (in 1/12-beat grid slots) gathered around prev_end_slot
LOOKAHEAD_OFFSETS: tuple[int, ...] = (-6, -3, 0, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 48)
NUM_LOOKAHEAD = len(LOOKAHEAD_OFFSETS)  # 14

# Physical cursor state vector size:
#   norm_xy(2) + heading(2) + wall_dist(4) + center_local(3) + prev_kind_onehot(5)
#   + is_odd_rep(1) + log_prev_dist(1) + 7-octave Fourier(28) = 46
_FOURIER_FREQS = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=np.float32)
CURSOR_STATE_DIM = 2 + 2 + 4 + 3 + 5 + 1 + 1 + 4 * len(_FOURIER_FREQS)  # 46

# Previous-object kind codes for cursor state
PREV_BOS = 0
PREV_CIRCLE = 1
PREV_SLIDER = 2
PREV_SPINNER = 3
PREV_SKIP = 4


def wrap_angle(rad: float) -> float:
    """Wrap angle to [-pi, pi)."""
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def quantize_dist(dist_px: float) -> tuple[int, float]:
    """Quantize pixel distance -> (bin_id in 0..95, sub-bin residual in [-0.5, 0.5])."""
    d = max(0.0, float(dist_px))
    if d < EXACT_STACK_THRESH_PX:
        return 0, 0.0
    centers = DIST_BIN_CENTERS[1:]
    idx = int(np.argmin(np.abs(centers - d))) + 1
    w = max(1e-3, float(DIST_BIN_WIDTHS[idx]))
    res = float(np.clip((d - float(DIST_BIN_CENTERS[idx])) / w, -0.5, 0.5))
    return idx, res


def dequantize_dist(bin_id: int, res: float = 0.0) -> float:
    b = int(np.clip(bin_id, 0, DIST_VOCAB - 1))
    if b == 0:
        return 0.0
    return max(0.0, float(DIST_BIN_CENTERS[b]) + float(np.clip(res, -0.5, 0.5)) * float(DIST_BIN_WIDTHS[b]))


def quantize_angle(rad: float) -> tuple[int, float]:
    """Quantize relative angle in [-pi, pi) -> (bin_id in 0..71, residual in [-0.5, 0.5])."""
    a = wrap_angle(rad)
    pos = a / ANGLE_BIN_STEP + (ANGLE_VOCAB // 2)
    b = int(math.floor(pos + 0.5))
    res = pos - b
    b = b % ANGLE_VOCAB
    return b, float(np.clip(res, -0.5, 0.5))


def dequantize_angle(bin_id: int, res: float = 0.0) -> float:
    b = int(bin_id) % ANGLE_VOCAB
    return wrap_angle(float(ANGLE_BIN_CENTERS[b]) + float(np.clip(res, -0.5, 0.5)) * ANGLE_BIN_STEP)


def quantize_table(val: float, table: np.ndarray) -> int:
    return int(np.argmin(np.abs(table - float(val))))


def encode_cursor_state(
    ex: float,
    ey: float,
    theta: float,
    prev_kind: int,
    prev_odd_rep: bool = False,
    prev_dist_px: float = 0.0,
) -> np.ndarray:
    """Build explicit 46-dim physical cursor state feature vector."""
    res = blood_encode_cursor_state(ex, ey, theta, prev_kind, prev_odd_rep, prev_dist_px)
    if res is not None:
        return res
    nx = (ex - 256.0) / 256.0
    ny = (ey - 192.0) / 192.0
    ct = math.cos(theta)
    st = math.sin(theta)

    # Signed wall clearances
    w_left = ex / PLAYFIELD_W
    w_right = (PLAYFIELD_W - ex) / PLAYFIELD_W
    w_top = ey / PLAYFIELD_H
    w_bot = (PLAYFIELD_H - ey) / PLAYFIELD_H

    # Vector to playfield center rotated into cursor's local heading frame
    cx = 256.0 - ex
    cy = 192.0 - ey
    center_fwd = (cx * ct + cy * st) / 256.0
    center_left = (-cx * st + cy * ct) / 256.0
    center_dist = math.hypot(cx, cy) / 320.0

    kind_oh = np.zeros(5, dtype=np.float32)
    kind_oh[int(np.clip(prev_kind, 0, 4))] = 1.0

    # Multi-frequency Fourier encoding of normalized playfield coords
    px = nx * math.pi * _FOURIER_FREQS
    py = ny * math.pi * _FOURIER_FREQS
    fourier = np.concatenate([np.sin(px), np.cos(px), np.sin(py), np.cos(py)]).astype(np.float32)

    head = np.array(
        [
            nx, ny, ct, st,
            w_left, w_right, w_top, w_bot,
            center_fwd, center_left, center_dist,
            *kind_oh.tolist(),
            1.0 if prev_odd_rep else 0.0,
            math.log1p(max(0.0, prev_dist_px)) / 6.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([head, fourier], axis=0)


def encode_slider_local_curve(
    u_vec: np.ndarray,
    pixel_length: float,
    theta_in: float,
) -> tuple[int, int, int, int, int, int]:
    """Encode normalized (u1, u2, u3) slider curve into multimodal local polar + chord bins.

    Returns ``(exit_ang_bin, chord_ratio_bin, c1_along_bin, c1_perp_bin, c2_along_bin, c2_perp_bin)``.
    """
    u = np.asarray(u_vec, dtype=np.float64).reshape(3, 2)
    scale = max(float(pixel_length), MIN_SLIDER_SCALE_PX)
    p1 = u[0] * scale
    p2 = u[1] * scale
    p3 = u[2] * scale
    chord_len = float(math.hypot(p3[0], p3[1]))

    if chord_len < 3.0:
        # Degenerate / closed-loop slider: orient along p1 or theta_in
        ref_ang = math.atan2(p1[1], p1[0]) if math.hypot(p1[0], p1[1]) >= 2.0 else theta_in
        exit_bin, _ = quantize_angle(ref_ang - theta_in)
        return exit_bin, 0, quantize_table(0.333, C1_ALONG_CENTERS), C_PERP_ZERO_BIN, quantize_table(0.667, C2_ALONG_CENTERS), C_PERP_ZERO_BIN

    chord_ang = math.atan2(p3[1], p3[0])
    exit_bin, _ = quantize_angle(chord_ang - theta_in)
    chord_ratio = float(np.clip(chord_len / scale, 0.16, 1.00))
    cr_bin = quantize_table(chord_ratio, CHORD_RATIO_CENTERS)

    ux, uy = p3[0] / chord_len, p3[1] / chord_len
    # Chord-frame coordinates (along chord, perpendicular left of chord)
    c1a = (p1[0] * ux + p1[1] * uy) / chord_len
    c1p = (-p1[0] * uy + p1[1] * ux) / chord_len
    c2a = (p2[0] * ux + p2[1] * uy) / chord_len
    c2p = (-p2[0] * uy + p2[1] * ux) / chord_len

    # Snap near-linear sliders to exact zero-perp bin so straight sliders stay razor-sharp
    if abs(c1p) * chord_len < 2.2 and abs(c2p) * chord_len < 2.2 and chord_ratio > 0.96:
        c1p_bin = C_PERP_ZERO_BIN
        c2p_bin = C_PERP_ZERO_BIN
        cr_bin = CHORD_RATIO_VOCAB - 1
    else:
        c1p_bin = quantize_table(c1p, C_PERP_CENTERS)
        c2p_bin = quantize_table(c2p, C_PERP_CENTERS)

    c1a_bin = quantize_table(c1a, C1_ALONG_CENTERS)
    c2a_bin = quantize_table(c2a, C2_ALONG_CENTERS)
    return exit_bin, cr_bin, c1a_bin, c1p_bin, c2a_bin, c2p_bin


def decode_slider_local_curve(
    theta_in: float,
    exit_ang_bin: int,
    chord_ratio_bin: int,
    c1_along_bin: int,
    c1_perp_bin: int,
    c2_along_bin: int,
    c2_perp_bin: int,
) -> tuple[np.ndarray, float]:
    """Decode slider local polar bins -> normalized `(u1, u2, u3)` of shape `(3, 2)` and exit tangent angle."""
    res = blood_decode_slider_curve(
        theta_in, exit_ang_bin, chord_ratio_bin, c1_along_bin, c1_perp_bin, c2_along_bin, c2_perp_bin
    )
    if res is not None:
        return res
    chord_ang = wrap_angle(theta_in + dequantize_angle(exit_ang_bin, 0.0))
    ux, uy = math.cos(chord_ang), math.sin(chord_ang)
    px, py = -uy, ux  # perpendicular left

    cr = float(CHORD_RATIO_CENTERS[int(np.clip(chord_ratio_bin, 0, CHORD_RATIO_VOCAB - 1))])
    c1a = float(C1_ALONG_CENTERS[int(np.clip(c1_along_bin, 0, C_ALONG_VOCAB - 1))])
    c1p = float(C_PERP_CENTERS[int(np.clip(c1_perp_bin, 0, C_PERP_VOCAB - 1))])
    c2a = float(C2_ALONG_CENTERS[int(np.clip(c2_along_bin, 0, C_ALONG_VOCAB - 1))])
    c2p = float(C_PERP_CENTERS[int(np.clip(c2_perp_bin, 0, C_PERP_VOCAB - 1))])

    u1 = np.array([cr * (c1a * ux + c1p * px), cr * (c1a * uy + c1p * py)], dtype=np.float32)
    u2 = np.array([cr * (c2a * ux + c2p * px), cr * (c2a * uy + c2p * py)], dtype=np.float32)
    u3 = np.array([cr * ux, cr * uy], dtype=np.float32)
    u_vec = np.stack([u1, u2, u3], axis=0)

    # Approximate exit tangent at slider tail (from u2 -> u3)
    tdx, tdy = float(u3[0] - u2[0]), float(u3[1] - u2[1])
    exit_tangent = math.atan2(tdy, tdx) if math.hypot(tdx, tdy) > 1e-4 else chord_ang
    return u_vec, wrap_angle(exit_tangent)


def advance_slider_cursor(
    hx: float,
    hy: float,
    u_vec: np.ndarray,
    pixel_length: float,
    repeats: int,
    theta_in: float,
) -> tuple[float, float, float]:
    """Compute exact physical `(end_x, end_y, exit_theta)` after completing a slider."""
    res = blood_advance_slider_cursor(hx, hy, u_vec, pixel_length, repeats, theta_in)
    if res is not None:
        return res
    scale = max(float(pixel_length), MIN_SLIDER_SCALE_PX)
    u = np.asarray(u_vec, dtype=np.float64).reshape(3, 2)
    if int(repeats) % 2 == 1:
        ex = float(np.clip(hx + scale * u[2, 0], 4.0, PLAYFIELD_W - 4.0))
        ey = float(np.clip(hy + scale * u[2, 1], 4.0, PLAYFIELD_H - 4.0))
        tdx, tdy = u[2, 0] - u[1, 0], u[2, 1] - u[1, 1]
        if math.hypot(tdx, tdy) < 1e-4:
            tdx, tdy = u[2, 0], u[2, 1]
        exit_theta = math.atan2(tdy, tdx) if math.hypot(tdx, tdy) > 1e-4 else theta_in
    else:
        ex, ey = hx, hy
        tdx, tdy = -u[0, 0], -u[0, 1]
        if math.hypot(tdx, tdy) < 1e-4:
            tdx, tdy = -u[2, 0], -u[2, 1]
        exit_theta = math.atan2(tdy, tdx) if math.hypot(tdx, tdy) > 1e-4 else wrap_angle(theta_in + math.pi)
    return ex, ey, wrap_angle(exit_theta)


def compute_valid_polar_masks(
    ex: float,
    ey: float,
    theta: float,
    *,
    dt_tail_ms: float = 200.0,
    prev_was_slider: bool = False,
    margin: float = 24.0,
    apply_physics: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized boolean masks `(valid_dist[96], valid_pair[96, 72])` for in-bounds + physics-safe placement.

    - Guarantees every sampled `(dist, angle)` lands inside `[margin, 512-margin] x [margin, 384-margin]`.
    - When `apply_physics=True`, masks impossible slider-tail teleports, >325 px fast cross-screen jumps,
      and acute high-speed 180° snaps directly in logit space.
    """
    res = blood_valid_polar_masks(ex, ey, theta, dt_tail_ms, prev_was_slider, margin, apply_physics)
    if res is not None:
        return res
    ang_abs = theta + ANGLE_BIN_CENTERS[None, :]     # (1, 72)
    dist = DIST_BIN_CENTERS[:, None]                 # (96, 1)
    hx = ex + dist * np.cos(ang_abs)                 # (96, 72)
    hy = ey + dist * np.sin(ang_abs)                 # (96, 72)

    in_bounds = (
        (hx >= margin)
        & (hx <= PLAYFIELD_W - margin)
        & (hy >= margin)
        & (hy <= PLAYFIELD_H - margin)
    )
    # Exact stack (bin 0) is always allowed if cursor is in playfield
    if 4.0 <= ex <= PLAYFIELD_W - 4.0 and 4.0 <= ey <= PLAYFIELD_H - 4.0:
        in_bounds[0, :] = True

    valid = in_bounds.copy()
    if apply_physics:
        dt = max(1.0, float(dt_tail_ms))
        if prev_was_slider and dt <= 115.0:
            max_d = min(155.0, 1.55 * dt)
            valid &= dist <= max_d
        if dt <= 230.0:
            valid &= dist <= 325.0
        if dt <= 120.0:
            rel_deg = np.abs(np.degrees(ANGLE_BIN_CENTERS))[None, :]
            bad_snap = (dist >= 28.0) & (rel_deg >= 145.0)
            valid &= ~bad_snap

    # Fallback to pure in-bounds if physics over-constrained a corner case
    if not valid.any():
        valid = in_bounds
    if not valid.any():
        valid[0, :] = True

    valid_dist = valid.any(axis=1)
    return valid_dist, valid


def compute_valid_slider_exit_mask(
    hx: float,
    hy: float,
    theta_in: float,
    pixel_length: float,
    margin: float = 12.0,
) -> np.ndarray:
    """Boolean mask `(72,)` of slider exit angles whose chord stays comfortably in-bounds."""
    res = blood_valid_slider_exit_mask(hx, hy, theta_in, pixel_length, margin)
    if res is not None:
        return res
    ang_abs = theta_in + ANGLE_BIN_CENTERS
    # Check at 0.85 * pixel_length so slightly curved sliders also remain cleanly inside playfield
    check_len = max(16.0, float(pixel_length) * 0.88)
    tx = hx + check_len * np.cos(ang_abs)
    ty = hy + check_len * np.sin(ang_abs)
    valid = (
        (tx >= margin)
        & (tx <= PLAYFIELD_W - margin)
        & (ty >= margin)
        & (ty <= PLAYFIELD_H - margin)
    )
    if not valid.any():
        # Pick the top-8 angles closest to playfield center
        dist_center = np.hypot(tx - 256.0, ty - 192.0)
        best = np.argsort(dist_center)[:8]
        valid[best] = True
    return valid


@dataclass
class MappuSequence:
    """Complete full-song Mappu autoregressive event sequence aligned to the canonical 1/12-beat grid."""

    # Beat-grid arrays (length T)
    slot_time_ms: np.ndarray        # (T,) float32
    beat_pos: np.ndarray            # (T,) float32
    grid_cond: np.ndarray           # (T, GRID_COND_DIM) float32
    redlines: list[tuple[float, float, int]]

    # Event sequence arrays (length L = N_objects + N_skips + 1 EOS)
    prev_end_slot: np.ndarray       # (L,) int32 beat-grid slot index BEFORE step i
    cur_start_slot: np.ndarray      # (L,) int32 beat-grid slot index AT step i (== prev_end_slot for EOS)
    step_beat_pos: np.ndarray       # (L,) float32 beat position for decoder Beat-Time RoPE
    cursor_state: np.ndarray        # (L, CURSOR_STATE_DIM) float32 explicit cursor state BEFORE step i

    # Discrete targets (length L)
    delta_tok: np.ndarray           # (L,) int16 in 0..97 (0..95 gap, 96=SKIP_48, 97=EOS)
    type_nc: np.ndarray             # (L,) uint8 in 0..5 (valid where delta_tok < 96)
    span_tok: np.ndarray            # (L,) uint8 in 0..48 (valid for sliders & spinners)
    repeat_tok: np.ndarray          # (L,) uint8 in 0..7 (valid for sliders)
    sv_tok: np.ndarray              # (L,) uint8 in 0..24 (valid for sliders)
    dist_tok: np.ndarray            # (L,) uint8 in 0..95 (valid for circles & sliders)
    angle_tok: np.ndarray           # (L,) uint8 in 0..71 (valid for circles & sliders when dist_tok > 0)
    exit_ang_tok: np.ndarray        # (L,) uint8 in 0..71 (valid for sliders)
    chord_ratio_tok: np.ndarray     # (L,) uint8 in 0..24 (valid for sliders)
    c1_along_tok: np.ndarray        # (L,) uint8 in 0..20 (valid for sliders)
    c1_perp_tok: np.ndarray         # (L,) uint8 in 0..32 (valid for sliders)
    c2_along_tok: np.ndarray        # (L,) uint8 in 0..20 (valid for sliders)
    c2_perp_tok: np.ndarray         # (L,) uint8 in 0..32 (valid for sliders)

    # Continuous sub-bin residuals (length L)
    dist_res: np.ndarray            # (L,) float32 in [-0.5, 0.5]
    angle_res: np.ndarray           # (L,) float32 in [-0.5, 0.5]

    # Validity masks for loss (length L, bool)
    is_obj: np.ndarray              # (L,) bool: delta_tok < 96
    is_placed: np.ndarray           # (L,) bool: circle or slider (has polar dist)
    is_moving: np.ndarray           # (L,) bool: circle or slider with dist_tok > 0 (has polar angle)
    is_slider: np.ndarray           # (L,) bool: slider (has span, repeats, sv, exit_ang, curve)
    is_spinner: np.ndarray          # (L,) bool: spinner (has span duration)

    # Song/beatmap metadata
    global_cond: np.ndarray         # (GLOBAL_COND_DIM,) float32
    circle_size: float
    approach_rate: float
    overall_difficulty: float
    hp_drain_rate: float
    slider_multiplier: float
    target_sr: float
    aim_sr: float
    speed_sr: float
    beatmap_id: int = 0
    beatmap_set_id: int = 0
    user_id: int = 0
    mapper_id: int = 0
    tag_vec: np.ndarray | None = None
    audio_digest: str = ""
    audio_path: str = ""
    beatmap_path: str = ""
    song_key: str = ""

    @property
    def n_steps(self) -> int:
        return int(len(self.delta_tok))

    @property
    def n_slots(self) -> int:
        return int(len(self.slot_time_ms))


def _snap_times_to_slots(slot_time_ms: np.ndarray, times_ms: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(slot_time_ms, times_ms), 0, len(slot_time_ms) - 1)
    prev_idx = np.maximum(idx - 1, 0)
    use_prev = (idx > 0) & (np.abs(slot_time_ms[prev_idx] - times_ms) < np.abs(slot_time_ms[idx] - times_ms))
    return np.where(use_prev, prev_idx, idx).astype(np.int32)


def _encode_from_arrays(
    *,
    slot_time_ms: np.ndarray,
    beat_pos: np.ndarray,
    grid_cond: np.ndarray,
    redlines: list[tuple[float, float, int]],
    obj_type: np.ndarray,
    target_geo: np.ndarray,
    time_ms: np.ndarray,
    end_time_ms: np.ndarray,
    pixel_length: np.ndarray,
    repeats: np.ndarray,
    new_combo: np.ndarray,
    global_cond: np.ndarray,
    circle_size: float,
    approach_rate: float,
    overall_difficulty: float,
    hp_drain_rate: float,
    slider_multiplier: float,
    target_sr: float,
    aim_sr: float,
    speed_sr: float,
    beatmap_id: int = 0,
    beatmap_set_id: int = 0,
    user_id: int = 0,
    mapper_id: int = 0,
    tag_vec: np.ndarray | None = None,
    audio_digest: str = "",
    audio_path: str = "",
    beatmap_path: str = "",
    song_key: str = "",
    max_steps: int | None = None,
) -> MappuSequence | None:
    T = int(len(slot_time_ms))
    N = int(len(obj_type))
    if T < 16 or N < 8:
        return None

    slot_time_f64 = np.asarray(slot_time_ms, dtype=np.float64)
    beat_pos_f64 = np.asarray(beat_pos, dtype=np.float64)
    start_slots = _snap_times_to_slots(slot_time_f64, np.asarray(time_ms, dtype=np.float64))
    end_slots = _snap_times_to_slots(slot_time_f64, np.asarray(end_time_ms, dtype=np.float64))

    heads = denormalize_head_xy(np.asarray(target_geo[:, 0:2], dtype=np.float32))
    u_all = np.asarray(target_geo[:, 2:8], dtype=np.float32).reshape(N, 3, 2)

    prev_end_slot_list: list[int] = []
    cur_start_slot_list: list[int] = []
    step_bp_list: list[float] = []
    cursor_list: list[np.ndarray] = []

    delta_list: list[int] = []
    type_nc_list: list[int] = []
    span_list: list[int] = []
    rep_list: list[int] = []
    sv_list: list[int] = []
    dist_list: list[int] = []
    angle_list: list[int] = []
    exit_ang_list: list[int] = []
    cr_list: list[int] = []
    c1a_list: list[int] = []
    c1p_list: list[int] = []
    c2a_list: list[int] = []
    c2p_list: list[int] = []
    dist_res_list: list[float] = []
    ang_res_list: list[float] = []

    is_obj_list: list[bool] = []
    is_placed_list: list[bool] = []
    is_moving_list: list[bool] = []
    is_slider_list: list[bool] = []
    is_spinner_list: list[bool] = []

    cur_slot = 0
    ex, ey = 256.0, 192.0
    theta = 0.0
    prev_kind = PREV_BOS
    prev_odd_rep = False
    prev_dist = 0.0
    sm = max(0.2, float(slider_multiplier))

    def _append_step(
        p_slot: int,
        c_slot: int,
        cstate: np.ndarray,
        delta: int,
        t_nc: int = 0,
        sp: int = 0,
        rp: int = 0,
        sv: int = SV_DEFAULT_BIN,
        d_bin: int = 0,
        a_bin: int = ANGLE_VOCAB // 2,
        ex_bin: int = SLIDER_EXIT_VOCAB // 2,
        cr_bin: int = CHORD_RATIO_VOCAB - 1,
        c1a_bin: int = 8,
        c1p_bin: int = C_PERP_ZERO_BIN,
        c2a_bin: int = 12,
        c2p_bin: int = C_PERP_ZERO_BIN,
        d_res: float = 0.0,
        a_res: float = 0.0,
        m_obj: bool = False,
        m_placed: bool = False,
        m_moving: bool = False,
        m_slider: bool = False,
        m_spinner: bool = False,
    ) -> None:
        p_s = int(np.clip(p_slot, 0, T - 1))
        c_s = int(np.clip(c_slot, 0, T - 1))
        prev_end_slot_list.append(p_s)
        cur_start_slot_list.append(c_s)
        step_bp_list.append(float(beat_pos_f64[p_s]))
        cursor_list.append(cstate)
        delta_list.append(delta)
        type_nc_list.append(t_nc)
        span_list.append(sp)
        rep_list.append(rp)
        sv_list.append(sv)
        dist_list.append(d_bin)
        angle_list.append(a_bin)
        exit_ang_list.append(ex_bin)
        cr_list.append(cr_bin)
        c1a_list.append(c1a_bin)
        c1p_list.append(c1p_bin)
        c2a_list.append(c2a_bin)
        c2p_list.append(c2p_bin)
        dist_res_list.append(d_res)
        ang_res_list.append(a_res)
        is_obj_list.append(m_obj)
        is_placed_list.append(m_placed)
        is_moving_list.append(m_moving)
        is_slider_list.append(m_slider)
        is_spinner_list.append(m_spinner)

    for i in range(N):
        if max_steps is not None and len(delta_list) >= max_steps - 1:
            break

        s_slot = int(start_slots[i])
        e_slot = max(s_slot, int(end_slots[i]))
        # Enforce monotonicity against previous object end (allow 0 only if previous was slider/spinner)
        if s_slot < cur_slot:
            s_slot = cur_slot
            e_slot = max(e_slot, s_slot)

        # Emit SKIP_48 tokens for breaks / intros > 95 slots
        while s_slot - cur_slot > DELTA_MAX_GAP:
            if max_steps is not None and len(delta_list) >= max_steps - 2:
                break
            cstate = encode_cursor_state(ex, ey, theta, prev_kind, prev_odd_rep, prev_dist)
            next_skip_slot = min(T - 1, cur_slot + 48)
            _append_step(cur_slot, next_skip_slot, cstate, DELTA_SKIP_48)
            cur_slot = next_skip_slot
            prev_kind = PREV_SKIP
            prev_odd_rep = False

        gap = int(np.clip(s_slot - cur_slot, 0, DELTA_MAX_GAP))
        actual_s = min(T - 1, cur_slot + gap)
        ot = int(obj_type[i])
        nc = 1 if int(new_combo[i]) else 0
        t_nc = int(np.clip(ot * 2 + nc, 0, TYPE_NC_VOCAB - 1))

        cstate = encode_cursor_state(ex, ey, theta, prev_kind, prev_odd_rep, prev_dist)

        if ot == OBJ_SPINNER:
            dur_slots = max(4, e_slot - actual_s)
            sp_tok = int(np.clip(round(dur_slots / 4.0), 1, SPAN_VOCAB - 1))
            _append_step(
                cur_slot, actual_s, cstate, gap,
                t_nc=t_nc, sp=sp_tok,
                m_obj=True, m_spinner=True,
            )
            cur_slot = min(T - 1, actual_s + sp_tok * 4)
            ex, ey = 256.0, 192.0
            prev_kind = PREV_SPINNER
            prev_odd_rep = False
            prev_dist = 0.0
            continue

        hx = float(np.clip(heads[i, 0], 0.0, PLAYFIELD_W))
        hy = float(np.clip(heads[i, 1], 0.0, PLAYFIELD_H))
        dx = hx - ex
        dy = hy - ey
        dist_px = math.hypot(dx, dy)
        d_bin, d_res = quantize_dist(dist_px)

        if d_bin == 0:
            theta_in = theta
            a_bin, a_res = ANGLE_VOCAB // 2, 0.0
            moving = False
        else:
            abs_ang = math.atan2(dy, dx)
            a_bin, a_res = quantize_angle(abs_ang - theta)
            theta_in = wrap_angle(abs_ang)
            moving = True

        if ot == OBJ_CIRCLE:
            _append_step(
                cur_slot, actual_s, cstate, gap,
                t_nc=t_nc, d_bin=d_bin, a_bin=a_bin,
                d_res=d_res, a_res=a_res,
                m_obj=True, m_placed=True, m_moving=moving,
            )
            cur_slot = actual_s
            ex, ey = hx, hy
            theta = theta_in
            prev_kind = PREV_CIRCLE
            prev_odd_rep = False
            prev_dist = dist_px
        else:
            # Slider
            rep = int(np.clip(int(repeats[i]), 1, REPEAT_VOCAB))
            tot_slots = max(rep, e_slot - actual_s)
            sp_per_rep = int(np.clip(round(tot_slots / rep), 1, SPAN_VOCAB - 1))
            est_end_slot = min(T - 1, actual_s + sp_per_rep * rep)
            span_beats = max(1e-3, (beat_pos_f64[est_end_slot] - beat_pos_f64[actual_s]) / rep)
            pl = max(MIN_SLIDER_SCALE_PX, float(pixel_length[i]))
            sv_mult = float(np.clip(pl / (span_beats * 100.0 * sm), SV_TABLE[0], SV_TABLE[-1]))
            sv_bin = quantize_table(sv_mult, SV_TABLE)

            ex_bin, cr_bin, c1a_bin, c1p_bin, c2a_bin, c2p_bin = encode_slider_local_curve(
                u_all[i], pl, theta_in
            )
            _append_step(
                cur_slot, actual_s, cstate, gap,
                t_nc=t_nc, sp=sp_per_rep, rp=rep - 1, sv=sv_bin,
                d_bin=d_bin, a_bin=a_bin,
                ex_bin=ex_bin, cr_bin=cr_bin,
                c1a_bin=c1a_bin, c1p_bin=c1p_bin, c2a_bin=c2a_bin, c2p_bin=c2p_bin,
                d_res=d_res, a_res=a_res,
                m_obj=True, m_placed=True, m_moving=moving, m_slider=True,
            )
            cur_slot = est_end_slot
            ex, ey, theta = advance_slider_cursor(hx, hy, u_all[i], pl, rep, theta_in)
            prev_kind = PREV_SLIDER
            prev_odd_rep = (rep % 2 == 1)
            prev_dist = dist_px

    # Terminal EOS step
    cstate_eos = encode_cursor_state(ex, ey, theta, prev_kind, prev_odd_rep, prev_dist)
    _append_step(cur_slot, cur_slot, cstate_eos, DELTA_EOS)

    return MappuSequence(
        slot_time_ms=np.asarray(slot_time_ms, dtype=np.float32),
        beat_pos=np.asarray(beat_pos, dtype=np.float32),
        grid_cond=np.asarray(grid_cond, dtype=np.float32),
        redlines=list(redlines),
        prev_end_slot=np.asarray(prev_end_slot_list, dtype=np.int32),
        cur_start_slot=np.asarray(cur_start_slot_list, dtype=np.int32),
        step_beat_pos=np.asarray(step_bp_list, dtype=np.float32),
        cursor_state=np.stack(cursor_list, axis=0).astype(np.float32),
        delta_tok=np.asarray(delta_list, dtype=np.int16),
        type_nc=np.asarray(type_nc_list, dtype=np.uint8),
        span_tok=np.asarray(span_list, dtype=np.uint8),
        repeat_tok=np.asarray(rep_list, dtype=np.uint8),
        sv_tok=np.asarray(sv_list, dtype=np.uint8),
        dist_tok=np.asarray(dist_list, dtype=np.uint8),
        angle_tok=np.asarray(angle_list, dtype=np.uint8),
        exit_ang_tok=np.asarray(exit_ang_list, dtype=np.uint8),
        chord_ratio_tok=np.asarray(cr_list, dtype=np.uint8),
        c1_along_tok=np.asarray(c1a_list, dtype=np.uint8),
        c1_perp_tok=np.asarray(c1p_list, dtype=np.uint8),
        c2_along_tok=np.asarray(c2a_list, dtype=np.uint8),
        c2_perp_tok=np.asarray(c2p_list, dtype=np.uint8),
        dist_res=np.asarray(dist_res_list, dtype=np.float32),
        angle_res=np.asarray(ang_res_list, dtype=np.float32),
        is_obj=np.asarray(is_obj_list, dtype=bool),
        is_placed=np.asarray(is_placed_list, dtype=bool),
        is_moving=np.asarray(is_moving_list, dtype=bool),
        is_slider=np.asarray(is_slider_list, dtype=bool),
        is_spinner=np.asarray(is_spinner_list, dtype=bool),
        global_cond=np.asarray(global_cond, dtype=np.float32),
        circle_size=float(circle_size),
        approach_rate=float(approach_rate),
        overall_difficulty=float(overall_difficulty),
        hp_drain_rate=float(hp_drain_rate),
        slider_multiplier=sm,
        target_sr=float(target_sr),
        aim_sr=float(aim_sr),
        speed_sr=float(speed_sr),
        beatmap_id=int(beatmap_id),
        beatmap_set_id=int(beatmap_set_id),
        user_id=int(user_id),
        mapper_id=int(mapper_id),
        tag_vec=tag_vec,
        audio_digest=audio_digest,
        audio_path=audio_path,
        beatmap_path=beatmap_path,
        song_key=song_key,
    )


def encode_beatmap(
    bm: Beatmap,
    *,
    target_sr: float,
    aim_sr: float = 0.0,
    speed_sr: float = 0.0,
    year: float = 2022.0,
    beatmap_id: int = 0,
    beatmap_set_id: int = 0,
    user_id: int = 0,
    mapper_id: int = 0,
    tag_vec: np.ndarray | None = None,
    audio_digest: str = "",
    audio_path: str = "",
    beatmap_path: str = "",
    song_key: str = "",
    max_slots: int | None = None,
    max_steps: int | None = None,
) -> MappuSequence | None:
    """Parse an osu!standard `Beatmap` directly into a full-song `MappuSequence`."""
    pb = extract_placement_beatmap(
        bm,
        target_sr=target_sr,
        aim_sr=aim_sr,
        speed_sr=speed_sr,
        year=year,
        beatmap_id=beatmap_id,
        beatmap_set_id=beatmap_set_id,
        audio_path=audio_path,
        beatmap_path=beatmap_path,
    )
    if pb is None or pb.n_objects < 8:
        return None

    redlines, all_tps = _extract_timing_tables(bm)
    if not redlines:
        return None
    start_ms = min(float(pb.time_ms[0]), float(redlines[0][0]))
    end_ms = max(float(pb.end_time_ms[-1]) + 250.0, start_ms + 5000.0)
    slot_time, beat_pos, _subdiv, grid_cond = build_beat_grid_from_redlines(
        redlines, start_ms, end_ms, all_tps=all_tps, max_slots=max_slots
    )
    return _encode_from_arrays(
        slot_time_ms=slot_time,
        beat_pos=beat_pos,
        grid_cond=grid_cond,
        redlines=redlines,
        obj_type=pb.obj_type,
        target_geo=pb.target,
        time_ms=pb.time_ms,
        end_time_ms=pb.end_time_ms,
        pixel_length=pb.pixel_length,
        repeats=pb.repeats,
        new_combo=pb.new_combo,
        global_cond=pb.global_cond,
        circle_size=pb.circle_size,
        approach_rate=float(bm.approach_rate),
        overall_difficulty=float(bm.overall_difficulty),
        hp_drain_rate=float(bm.hp_drain_rate),
        slider_multiplier=pb.slider_multiplier,
        target_sr=pb.target_sr,
        aim_sr=pb.aim_sr,
        speed_sr=pb.speed_sr,
        beatmap_id=beatmap_id,
        beatmap_set_id=beatmap_set_id,
        user_id=user_id,
        mapper_id=mapper_id,
        tag_vec=tag_vec,
        audio_digest=audio_digest,
        audio_path=audio_path,
        beatmap_path=beatmap_path,
        song_key=song_key,
        max_steps=max_steps,
    )


def encode_joined_shards(
    r1: dict,
    r2: dict,
    *,
    max_steps: int | None = None,
) -> MappuSequence | None:
    """Zero-download join of a cached Stage 1 `web_shards_v2_snap24` record + Stage 2 `placement/web_shards` record."""
    return _encode_from_arrays(
        slot_time_ms=np.asarray(r1["slot_time_ms"], dtype=np.float32),
        beat_pos=np.asarray(r1["beat_pos"], dtype=np.float32),
        grid_cond=np.asarray(r1["grid_cond"], dtype=np.float32),
        redlines=list(r1["redlines"]),
        obj_type=np.asarray(r2["obj_type"], dtype=np.uint8),
        target_geo=np.asarray(r2["target"], dtype=np.float32),
        time_ms=np.asarray(r2["time_ms"], dtype=np.float32),
        end_time_ms=np.asarray(r2["end_time_ms"], dtype=np.float32),
        pixel_length=np.asarray(r2["pixel_length"], dtype=np.float32),
        repeats=np.asarray(r2["repeats"], dtype=np.int32),
        new_combo=np.asarray(r2["new_combo"], dtype=np.uint8),
        global_cond=np.asarray(r1["global_cond"], dtype=np.float32),
        circle_size=float(r1["circle_size"]),
        approach_rate=float(r1["approach_rate"]),
        overall_difficulty=float(r1["overall_difficulty"]),
        hp_drain_rate=float(r1["hp_drain_rate"]),
        slider_multiplier=float(r1["slider_multiplier"]),
        target_sr=float(r1["target_sr"]),
        aim_sr=float(r1["aim_sr"]),
        speed_sr=float(r1["speed_sr"]),
        beatmap_id=int(r1["beatmap_id"]),
        beatmap_set_id=int(r1["beatmap_set_id"]),
        user_id=int(r1.get("user_id", r2.get("user_id", 0))),
        mapper_id=int(r1.get("mapper_id", r2.get("mapper_id", 0))),
        tag_vec=np.asarray(r1["tag_vec"], dtype=np.float16) if r1.get("tag_vec") is not None else None,
        audio_digest=str(r1.get("audio_digest", "")),
        audio_path=str(r1.get("audio_path", "")),
        beatmap_path=str(r1.get("beatmap_path", "")),
        song_key=str(r1.get("song_key", "")),
        max_steps=max_steps,
    )


def sequence_to_events(seq: MappuSequence) -> list[dict]:
    """Deterministically roll out a `MappuSequence`'s polar-flow tokens back into 2D osu! hit objects."""
    T = seq.n_slots
    sm = max(0.2, float(seq.slider_multiplier))
    events: list[dict] = []

    cur_slot = 0
    ex, ey = 256.0, 192.0
    theta = 0.0

    for i in range(seq.n_steps):
        delta = int(seq.delta_tok[i])
        if delta == DELTA_EOS:
            break
        if delta == DELTA_SKIP_48:
            cur_slot = min(T - 1, cur_slot + 48)
            continue

        s_slot = min(T - 1, cur_slot + delta)
        t_ms = float(seq.slot_time_ms[s_slot])
        t_nc = int(seq.type_nc[i])
        ot = t_nc // 2
        nc = bool(t_nc % 2)

        if ot == OBJ_SPINNER:
            sp_tok = max(1, int(seq.span_tok[i]))
            e_slot = min(T - 1, s_slot + sp_tok * 4)
            events.append({
                "obj_type": OBJ_SPINNER,
                "new_combo": nc,
                "time_ms": t_ms,
                "end_time_ms": float(seq.slot_time_ms[e_slot]),
                "x": 256.0,
                "y": 192.0,
            })
            cur_slot = e_slot
            ex, ey = 256.0, 192.0
            continue

        d_bin = int(seq.dist_tok[i])
        dist_px = dequantize_dist(d_bin, float(seq.dist_res[i]))
        if d_bin == 0:
            hx, hy = ex, ey
            theta_in = theta
        else:
            rel_ang = dequantize_angle(int(seq.angle_tok[i]), float(seq.angle_res[i]))
            abs_ang = wrap_angle(theta + rel_ang)
            hx = float(np.clip(ex + dist_px * math.cos(abs_ang), 8.0, PLAYFIELD_W - 8.0))
            hy = float(np.clip(ey + dist_px * math.sin(abs_ang), 8.0, PLAYFIELD_H - 8.0))
            theta_in = abs_ang

        if ot == OBJ_CIRCLE:
            events.append({
                "obj_type": OBJ_CIRCLE,
                "new_combo": nc,
                "time_ms": t_ms,
                "end_time_ms": t_ms,
                "x": hx,
                "y": hy,
            })
            cur_slot = s_slot
            ex, ey = hx, hy
            theta = theta_in
        else:
            sp = max(1, int(seq.span_tok[i]))
            rep = int(seq.repeat_tok[i]) + 1
            sv_mult = float(SV_TABLE[int(np.clip(seq.sv_tok[i], 0, SV_VOCAB - 1))])
            e_slot = min(T - 1, s_slot + sp * rep)
            span_beats = max(1e-3, (float(seq.beat_pos[e_slot]) - float(seq.beat_pos[s_slot])) / rep)
            pl = max(MIN_SLIDER_SCALE_PX, span_beats * 100.0 * sm * sv_mult)
            u_vec, _ = decode_slider_local_curve(
                theta_in,
                int(seq.exit_ang_tok[i]),
                int(seq.chord_ratio_tok[i]),
                int(seq.c1_along_tok[i]),
                int(seq.c1_perp_tok[i]),
                int(seq.c2_along_tok[i]),
                int(seq.c2_perp_tok[i]),
            )
            events.append({
                "obj_type": OBJ_SLIDER,
                "new_combo": nc,
                "time_ms": t_ms,
                "end_time_ms": float(seq.slot_time_ms[e_slot]),
                "x": hx,
                "y": hy,
                "pixel_length": pl,
                "repeats": rep,
                "sv_mult": sv_mult,
                "u_vec": u_vec,
            })
            cur_slot = e_slot
            ex, ey, theta = advance_slider_cursor(hx, hy, u_vec, pl, rep, theta_in)

    return events


def decode_to_osu(
    *,
    slot_time_ms: np.ndarray,
    beat_pos: np.ndarray,
    redlines: Sequence[tuple[float, float, int]],
    events: Sequence[dict],
    title: str = "Generated",
    artist: str = "Unknown",
    creator: str = "Mappu",
    version: str = "Mappu 5.5",
    audio_filename: str = "audio.ogg",
    background_line: str = "",
    circle_size: float = 4.0,
    approach_rate: float = 9.2,
    overall_difficulty: float = 8.5,
    hp_drain_rate: float = 5.2,
    slider_multiplier: float = 1.7,
    slider_tick_rate: float = 1.0,
) -> str:
    """Serialize decoded Mappu events into a complete valid osu! v14 `.osu` file."""
    T = len(slot_time_ms)
    sm = max(0.4, float(slider_multiplier))
    sm_written = float(f"{sm:.2f}")

    # Build sorted uninherited redlines + inherited greenlines (SV resets to 1.0x on every redline in osu!)
    sorted_redlines = sorted(
        [(float(off), float(mpb), int(meter)) for off, mpb, meter in redlines],
        key=lambda x: x[0],
    )
    tp_entries: list[tuple[float, int, str]] = []
    for off, mpb, meter in sorted_redlines:
        tp_entries.append((off, 0, f"{off:.3f},{mpb:.10f},{meter},2,0,70,1,0"))

    # Pre-compute sanitized integer timestamps (snap objects within <1 ms before a redline onto it)
    ev_times: list[int] = []
    prev_t_int = -10**9
    for ev in events:
        t_f = float(ev["time_ms"])
        t_i = int(round(t_f))
        for off, _, _ in sorted_redlines:
            if t_i < off <= t_i + 1.0 and abs(t_f - off) <= 1.0:
                t_i = int(math.ceil(off))
                break
        if t_i <= prev_t_int:
            t_i = prev_t_int + 1
        ev_times.append(t_i)
        prev_t_int = t_i

    hit_lines: list[str] = []
    red_idx = 0
    cur_mpb = sorted_redlines[0][1] if sorted_redlines else 500.0
    cur_sv = 1.0
    prev_end_ms = -1e9
    break_periods: list[tuple[int, int]] = []

    for ev_i, ev in enumerate(events):
        t_ms = ev_times[ev_i]
        next_t_ms = ev_times[ev_i + 1] if (ev_i + 1) < len(ev_times) else None
        ot = int(ev["obj_type"])
        nc = 4 if ev.get("new_combo", False) else 0

        # osu! resets active inherited SV to 1.0x whenever crossing an uninherited redline
        while red_idx < len(sorted_redlines) and sorted_redlines[red_idx][0] <= float(t_ms) + 1e-6:
            cur_mpb = sorted_redlines[red_idx][1]
            cur_sv = 1.0
            red_idx += 1

        if prev_end_ms > 0 and t_ms - prev_end_ms >= 5000:
            b_start = int(round(prev_end_ms + 600))
            b_end = int(round(t_ms - 800))
            if b_end - b_start >= 1500:
                break_periods.append((b_start, b_end))

        if ot == OBJ_CIRCLE:
            x = int(round(float(np.clip(ev["x"], 8.0, PLAYFIELD_W - 8.0))))
            y = int(round(float(np.clip(ev["y"], 8.0, PLAYFIELD_H - 8.0))))
            hit_lines.append(f"{x},{y},{t_ms},{1 | nc},0,0:0:0:0:")
            prev_end_ms = max(prev_end_ms, float(t_ms))
        elif ot == OBJ_SLIDER:
            hx = float(np.clip(ev["x"], 8.0, PLAYFIELD_W - 8.0))
            hy = float(np.clip(ev["y"], 8.0, PLAYFIELD_H - 8.0))
            pl = max(16.0, float(ev["pixel_length"]))
            rep = max(1, int(ev["repeats"]))
            sv_mult = float(np.clip(ev.get("sv_mult", 1.0), 0.25, 4.0))

            # Guarantee slider tail never overlaps the next hit object (e.g. across a BPM change or rounding)
            actual_dur = (pl * rep * cur_mpb) / (100.0 * sm_written * sv_mult)
            if next_t_ms is not None and (t_ms + actual_dur) > (next_t_ms - 4.0):
                avail_ms = float(next_t_ms - t_ms) - 10.0
                if avail_ms < 25.0:
                    # Not enough room for a valid slider before next object -> fall back to a circle
                    hit_lines.append(f"{int(round(hx))},{int(round(hy))},{t_ms},{1 | nc},0,0:0:0:0:")
                    prev_end_ms = max(prev_end_ms, float(t_ms))
                    continue
                # Reduce repeats first if needed, then clamp pixel_length to fit cleanly
                while rep > 1 and (pl * rep * cur_mpb) / (100.0 * sm_written * sv_mult) > avail_ms:
                    rep -= 1
                max_pl = (avail_ms * 100.0 * sm_written * sv_mult) / (rep * cur_mpb)
                if max_pl < 16.0:
                    hit_lines.append(f"{int(round(hx))},{int(round(hy))},{t_ms},{1 | nc},0,0:0:0:0:")
                    prev_end_ms = max(prev_end_ms, float(t_ms))
                    continue
                pl = min(pl, max_pl)
                actual_dur = (pl * rep * cur_mpb) / (100.0 * sm_written * sv_mult)

            if abs(sv_mult - cur_sv) > 1e-3:
                tp_entries.append((float(t_ms), 1, f"{t_ms},{-100.0 / sv_mult:.10f},4,2,0,70,0,0"))
                cur_sv = sv_mult

            ctype, anchors = reconstruct_slider_curve(
                np.array([hx, hy], dtype=np.float64),
                np.asarray(ev["u_vec"], dtype=np.float64),
                pl,
            )
            anchor_str = "|".join(f"{ax}:{ay}" for ax, ay in anchors)
            hit_lines.append(
                f"{int(round(hx))},{int(round(hy))},{t_ms},{2 | nc},0,{ctype}|{anchor_str},{rep},{pl:.2f}"
            )
            prev_end_ms = max(prev_end_ms, float(t_ms) + actual_dur)
        elif ot == OBJ_SPINNER:
            end_ms = max(t_ms + 400, int(round(float(ev.get("end_time_ms", t_ms + 1200.0)))))
            if next_t_ms is not None:
                end_ms = min(end_ms, next_t_ms - 80)
            if end_ms < t_ms + 250:
                hit_lines.append(f"256,192,{t_ms},{1 | nc},0,0:0:0:0:")
                prev_end_ms = max(prev_end_ms, float(t_ms))
            else:
                hit_lines.append(f"256,192,{t_ms},{8 | nc},0,{end_ms},0:0:0:0:")
                prev_end_ms = max(prev_end_ms, float(end_ms))

    tp_entries.sort(key=lambda x: (x[0], x[1]))
    tp_lines = [line for _, _, line in tp_entries]

    ev_lines = ["//Background and Video events"]
    if background_line:
        ev_lines.append(background_line)
    ev_lines.append("//Break Periods")
    for bs, be in break_periods:
        ev_lines.append(f"2,{bs},{be}")

    preview_ms = int(round(float(slot_time_ms[min(T - 1, T // 3)]))) if T > 0 else -1
    header = f"""osu file format v14

[General]
AudioFilename: {audio_filename}
AudioLeadIn: 0
PreviewTime: {preview_ms}
Countdown: 0
SampleSet: Normal
StackLeniency: 0.7
Mode: 0
LetterboxInBreaks: 0
WidescreenStoryboard: 1

[Editor]
DistanceSpacing: 1.0
BeatDivisor: 4
GridSize: 4
TimelineZoom: 2.0

[Metadata]
Title:{title}
TitleUnicode:{title}
Artist:{artist}
ArtistUnicode:{artist}
Creator:{creator}
Version:{version}
Source:
Tags:mappu polar-flow beat-grid

[Difficulty]
HPDrainRate:{hp_drain_rate:.1f}
CircleSize:{circle_size:.1f}
OverallDifficulty:{overall_difficulty:.1f}
ApproachRate:{approach_rate:.1f}
SliderMultiplier:{sm:.2f}
SliderTickRate:{slider_tick_rate:.1f}

[Events]
"""
    return (
        header
        + "\n".join(ev_lines)
        + "\n\n[TimingPoints]\n"
        + "\n".join(tp_lines)
        + "\n\n[HitObjects]\n"
        + "\n".join(hit_lines)
        + "\n"
    )
