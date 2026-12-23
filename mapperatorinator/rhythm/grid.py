"""Canonical 1/12-beat grid representation, .osu parser, and FSM .osu skeleton serializer."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from slider import Beatmap, Circle, Slider, Spinner

from mapperatorinator.placement.schema import (
    GLOBAL_COND_DIM,
    _extract_timing_tables,
    build_global_cond,
)

# Canonical osu! 12-snap union per beat: exact union of {1/1, 1/2, 1/3, 1/4, 1/6, 1/8} in 1/24-beat ticks!
# Beat fractions: 0, 1/8, 1/6, 1/4, 1/3, 3/8, 1/2, 5/8, 2/3, 3/4, 5/6, 7/8
BEAT_SNAP_TICKS_24: tuple[int, ...] = (0, 3, 4, 6, 8, 9, 12, 15, 16, 18, 20, 21)
BEAT_SNAP_FRACS: np.ndarray = np.asarray([t / 24.0 for t in BEAT_SNAP_TICKS_24], dtype=np.float64)
SLOTS_PER_BEAT = len(BEAT_SNAP_TICKS_24)  # 12 slots/beat (zero extra compute vs 1/12, adds full 1/8 support!)

TOK_EMPTY = 0
TOK_CIRCLE = 1
TOK_SLIDER_HEAD = 2
TOK_SLIDER_BODY = 3
TOK_SLIDER_REPEAT = 4
TOK_SLIDER_TAIL = 5
TOK_SPINNER = 6
TOK_MASK = 7

NUM_RHYTHM_CLASSES = 7   # Output prediction classes (0..6)
RHYTHM_VOCAB_SIZE = 8    # Input embedding classes (0..6 + MASK=7)

GRID_COND_DIM = 13


@dataclass
class BeatGridMap:
    """Full-song 1/12-beat grid conditioning and discrete rhythm + aux targets."""

    slot_time_ms: np.ndarray     # (T,) float32 exact slot timestamp (ms)
    beat_pos: np.ndarray         # (T,) float32 continuous beat coordinate
    subdiv: np.ndarray           # (T,) uint8 in {0..11}
    grid_cond: np.ndarray        # (T, GRID_COND_DIM) float32
    tokens: np.ndarray           # (T,) uint8 in {0..6}
    new_combo: np.ndarray        # (T,) uint8 in {0, 1}
    sv_log: np.ndarray           # (T,) float32 log(eff_sv / base_sv) on SLIDER_HEAD slots

    redlines: list[tuple[float, float, int]]  # (offset_ms, beat_len_ms, meter)
    global_cond: np.ndarray      # (GLOBAL_COND_DIM,) float32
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
    audio_path: str = ""
    beatmap_path: str = ""

    @property
    def n_slots(self) -> int:
        return int(len(self.slot_time_ms))


def build_beat_grid_from_redlines(
    redlines: Sequence[tuple[float, float, int]],
    start_ms: float,
    end_ms: float,
    *,
    all_tps: Sequence[tuple[float, float, bool, bool]] | None = None,
    max_slots: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate canonical 1/12-beat grid arrays `(slot_time_ms, beat_pos, subdiv, grid_cond)`."""
    rls = sorted(
        [(float(o), max(30.0, float(mpb)), max(1, int(m))) for o, mpb, m in redlines],
        key=lambda x: x[0],
    )
    if not rls:
        rls = [(0.0, 500.0, 4)]

    # Deduplicate redlines within 2 ms
    dedup: list[tuple[float, float, int]] = [rls[0]]
    for off, mpb, meter in rls[1:]:
        if off - dedup[-1][0] >= 2.0:
            dedup.append((off, mpb, meter))
        else:
            dedup[-1] = (off, mpb, meter)
    rls = dedup

    times_list: list[float] = []
    beat_pos_list: list[float] = []
    subdiv_list: list[int] = []
    bar_frac_list: list[float] = []
    bpm_list: list[float] = []
    slot_dt_list: list[float] = []
    kiai_list: list[float] = []

    # Pre-sort kiai intervals if available
    kiai_pts = [(float(o), bool(k)) for o, _v, _u, k in (all_tps or [])]
    k_ptr = 0
    cur_kiai = 0.0

    cum_beats = 0.0
    end_limit = float(end_ms) + 20.0
    for r_idx, (r_off, mpb, meter) in enumerate(rls):
        next_off = rls[r_idx + 1][0] if r_idx + 1 < len(rls) else end_limit
        sec_end = min(next_off - 0.5, end_limit)
        bpm = 60000.0 / mpb

        # First integer beat covering max(start_ms, r_off) (or starting before r_off for section 0)
        sec_start = float(start_ms) if r_idx == 0 else max(float(start_ms), r_off)
        if sec_start >= sec_end:
            if r_idx + 1 < len(rls):
                cum_beats += max(0.0, next_off - r_off) / mpb
            continue

        b0 = int(math.floor((sec_start - r_off - 1e-4) / mpb))
        if r_idx > 0 and b0 < 0:
            b0 = 0
        b1 = int(math.ceil((sec_end - r_off + 1e-4) / mpb))

        for b in range(b0, b1 + 1):
            for sub in range(SLOTS_PER_BEAT):
                b_in_sec = float(b) + float(BEAT_SNAP_FRACS[sub])
                if r_idx > 0 and b_in_sec < -1e-6:
                    continue
                t = r_off + b_in_sec * mpb
                if t < sec_start - 1e-4 or t > sec_end + 1e-4:
                    continue
                if times_list and t <= times_list[-1] + 2.0:
                    continue
                while k_ptr < len(kiai_pts) and kiai_pts[k_ptr][0] <= t + 1.0:
                    cur_kiai = 1.0 if kiai_pts[k_ptr][1] else 0.0
                    k_ptr += 1

                dt_here = (t - times_list[-1]) if times_list else (mpb / 8.0)
                times_list.append(t)
                beat_pos_list.append(cum_beats + b_in_sec)
                subdiv_list.append(sub)
                bar_frac_list.append((b_in_sec / float(meter)) % 1.0)
                bpm_list.append(bpm)
                slot_dt_list.append(dt_here)
                kiai_list.append(cur_kiai)

                if max_slots is not None and len(times_list) >= max_slots:
                    break
            if max_slots is not None and len(times_list) >= max_slots:
                break
        if max_slots is not None and len(times_list) >= max_slots:
            break
        if r_idx + 1 < len(rls):
            cum_beats += max(0.0, next_off - r_off) / mpb

    if not times_list:
        times_list = [float(start_ms)]
        beat_pos_list = [0.0]
        subdiv_list = [0]
        bar_frac_list = [0.0]
        bpm_list = [120.0]
        slot_dt_list = [500.0 / SLOTS_PER_BEAT]
        kiai_list = [0.0]

    slot_time = np.asarray(times_list, dtype=np.float32)
    beat_pos = np.asarray(beat_pos_list, dtype=np.float32)
    beat_pos = beat_pos - beat_pos[0]
    subdiv = np.asarray(subdiv_list, dtype=np.uint8)
    bar_frac = np.asarray(bar_frac_list, dtype=np.float32)
    bpm_arr = np.asarray(bpm_list, dtype=np.float32)
    slot_dt = np.asarray(slot_dt_list, dtype=np.float32)
    kiai_arr = np.asarray(kiai_list, dtype=np.float32)

    ticks24 = np.asarray(BEAT_SNAP_TICKS_24, dtype=np.int32)[subdiv]
    beat_frac = BEAT_SNAP_FRACS[subdiv].astype(np.float32)
    span = max(1.0, float(slot_time[-1] - slot_time[0]))
    prog = np.clip((slot_time - slot_time[0]) / span, 0.0, 1.0)

    is_downbeat = (ticks24 == 0).astype(np.float32)
    is_half = ((ticks24 % 12) == 0).astype(np.float32)
    is_quarter = ((ticks24 % 6) == 0).astype(np.float32)
    is_triplet = ((ticks24 % 8) == 0).astype(np.float32)
    is_eighth = ((ticks24 % 3) == 0).astype(np.float32)

    grid_cond = np.stack(
        [
            np.sin(2.0 * math.pi * beat_frac),
            np.cos(2.0 * math.pi * beat_frac),
            np.sin(2.0 * math.pi * bar_frac),
            np.cos(2.0 * math.pi * bar_frac),
            (np.clip(bpm_arr, 40.0, 360.0) - 160.0) / 80.0,
            np.log1p(slot_dt / 50.0),
            prog,
            is_downbeat,
            is_half,
            is_quarter,
            is_triplet,
            is_eighth,
            kiai_arr,
        ],
        axis=-1,
    ).astype(np.float32)

    return slot_time, beat_pos, subdiv, grid_cond


def _nearest_slot(slot_time_ms: np.ndarray, t_ms: float) -> int:
    idx = int(np.searchsorted(slot_time_ms, t_ms))
    if idx <= 0:
        return 0
    if idx >= len(slot_time_ms):
        return len(slot_time_ms) - 1
    if abs(slot_time_ms[idx] - t_ms) < abs(slot_time_ms[idx - 1] - t_ms):
        return idx
    return idx - 1


def _sv_mult_at(t_ms: float, all_tps: Sequence[tuple[float, float, bool, bool]]) -> float:
    sv_mult = 1.0
    for off, val, is_uninherited, _kiai in all_tps:
        if off <= t_ms + 1.0:
            if is_uninherited:
                sv_mult = 1.0
            elif val < 0:
                sv_mult = float(np.clip(-100.0 / val, 0.1, 10.0))
        else:
            break
    return sv_mult


def extract_beat_grid_map(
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
    max_slots: int | None = None,
) -> BeatGridMap | None:
    """Parse an osu!std beatmap onto its canonical 1/12-beat grid."""
    if isinstance(beatmap, (str, Path)):
        beatmap_path = beatmap_path or str(beatmap)
        bm = Beatmap.from_path(str(beatmap))
    else:
        bm = beatmap

    if int(getattr(bm, "mode", 0)) != 0:
        return None

    raw_objs = bm.hit_objects(stacking=False)
    if not raw_objs or len(raw_objs) < 8:
        return None

    raw_objs = sorted(raw_objs, key=lambda o: o.time.total_seconds())
    redlines, all_tps = _extract_timing_tables(bm)
    base_sv = float(getattr(bm, "slider_multiplier", 1.4) or 1.4)

    first_t = float(raw_objs[0].time.total_seconds() * 1000.0)
    last_ho = raw_objs[-1]
    last_end = getattr(last_ho, "end_time", None)
    last_t = float((last_end if last_end is not None else last_ho.time).total_seconds() * 1000.0)
    if last_t <= first_t + 1000.0:
        return None

    # Include small 1-beat padding before first note & after last note for full musical context
    start_ms = max(0.0, first_t - 500.0)
    end_ms = last_t + 500.0

    slot_time, beat_pos, subdiv, grid_cond = build_beat_grid_from_redlines(
        redlines, start_ms, end_ms, all_tps=all_tps, max_slots=max_slots
    )
    t_len = len(slot_time)
    if t_len < 16:
        return None

    tokens = np.zeros(t_len, dtype=np.uint8)
    new_combo = np.zeros(t_len, dtype=np.uint8)
    sv_log = np.zeros(t_len, dtype=np.float32)

    for ho in raw_objs:
        t0 = float(ho.time.total_seconds() * 1000.0)
        if t0 > slot_time[-1] + 50.0:
            break
        i0 = _nearest_slot(slot_time, t0)
        nc = 1 if bool(getattr(ho, "new_combo", False)) else 0

        if isinstance(ho, Circle):
            tokens[i0] = TOK_CIRCLE
            new_combo[i0] = nc
        elif isinstance(ho, Slider):
            rep = max(1, int(getattr(ho, "repeat", 1) or 1))
            end_t = getattr(ho, "end_time", None)
            if end_t is not None:
                t1 = float(end_t.total_seconds() * 1000.0)
            else:
                sv_m = _sv_mult_at(t0, all_tps)
                # Find active beat length
                mpb = redlines[0][1]
                for off, bl, _m in redlines:
                    if off <= t0 + 1.0:
                        mpb = bl
                length = max(1.0, float(getattr(ho, "length", 0.0) or 0.0))
                t1 = t0 + (length / max(1e-3, 100.0 * base_sv * sv_m)) * mpb * rep
            i1 = _nearest_slot(slot_time, t1)
            if i1 <= i0:
                tokens[i0] = TOK_CIRCLE
                new_combo[i0] = nc
                continue
            tokens[i0] = TOK_SLIDER_HEAD
            new_combo[i0] = nc
            sv_m = _sv_mult_at(t0, all_tps)
            sv_log[i0] = float(np.clip(math.log(max(0.1, sv_m)), -1.0, 1.0))

            # Fill interior slots with SLIDER_BODY, marking exact reverse-arrow repeat slots
            if i1 > i0 + 1:
                tokens[i0 + 1 : i1] = TOK_SLIDER_BODY
            if rep > 1:
                span_ms = (t1 - t0) / float(rep)
                for r in range(1, rep):
                    ir = _nearest_slot(slot_time, t0 + r * span_ms)
                    if i0 < ir < i1:
                        tokens[ir] = TOK_SLIDER_REPEAT
            tokens[i1] = TOK_SLIDER_TAIL
        else:  # Spinner
            end_t = getattr(ho, "end_time", None)
            t1 = float(end_t.total_seconds() * 1000.0) if end_t is not None else t0 + 1000.0
            i1 = max(i0, _nearest_slot(slot_time, t1))
            tokens[i0 : i1 + 1] = TOK_SPINNER
            new_combo[i0] = nc

    if int((tokens > 0).sum()) < 8:
        return None

    sr_val = float(target_sr) if (target_sr is not None and math.isfinite(target_sr) and target_sr > 0.0) else 5.0
    cs = float(getattr(bm, "circle_size", 4.0) or 4.0)
    ar = float(getattr(bm, "approach_rate", 9.0) or 9.0)
    od = float(getattr(bm, "overall_difficulty", 8.0) or 8.0)
    hp = float(getattr(bm, "hp_drain_rate", 5.0) or 5.0)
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

    return BeatGridMap(
        slot_time_ms=slot_time,
        beat_pos=beat_pos,
        subdiv=subdiv,
        grid_cond=grid_cond,
        tokens=tokens,
        new_combo=new_combo,
        sv_log=sv_log,
        redlines=redlines,
        global_cond=g_cond,
        circle_size=cs,
        approach_rate=ar,
        overall_difficulty=od,
        hp_drain_rate=hp,
        slider_multiplier=base_sv,
        target_sr=sr_val,
        aim_sr=float(aim_sr),
        speed_sr=float(speed_sr),
        beatmap_id=int(beatmap_id),
        beatmap_set_id=int(beatmap_set_id),
        audio_path=str(audio_path),
        beatmap_path=str(beatmap_path),
    )


def _active_beat_len(t_ms: float, redlines: Sequence[tuple[float, float, int]]) -> float:
    mpb = redlines[0][1]
    for off, bl, _m in redlines:
        if off <= t_ms + 1.0:
            mpb = bl
        else:
            break
    return max(30.0, float(mpb))


def grid_to_osu_text(
    tokens: np.ndarray,
    new_combo: np.ndarray,
    sv_log: np.ndarray,
    slot_time_ms: np.ndarray,
    beat_pos: np.ndarray,
    redlines: Sequence[tuple[float, float, int]],
    *,
    audio_filename: str = "audio.ogg",
    title: str = "Generated",
    title_unicode: str = "",
    artist: str = "Unknown",
    artist_unicode: str = "",
    creator: str = "Mapperatorinator-Gen2",
    version: str = "Stage1+2",
    background_filename: str = "",
    circle_size: float = 4.0,
    approach_rate: float = 9.0,
    overall_difficulty: float = 8.0,
    hp_drain_rate: float = 5.0,
    slider_multiplier: float = 1.6,
    slider_tick_rate: float = 1.0,
    max_slider_span_beats: float = 4.0,
    min_obj_gap_ms: float = 45.0,
) -> tuple[str, int]:
    """Deterministic FSM converting predicted 1/12-beat grid tokens into a 100% valid .osu skeleton.

    Placeholder 2D coordinates are written cleanly in-bounds so Stage 2 (PlacementDiT)
    can read exact timestamps, slider pixel_lengths, repeats, SV, and new combos,
    and replace 100% of the 2D layout.
    """
    n = len(tokens)
    rls = sorted(
        [(float(o), max(30.0, float(mpb)), max(1, int(m))) for o, mpb, m in redlines],
        key=lambda x: x[0],
    )
    if not rls:
        rls = [(0.0, 500.0, 4)]

    # Build hit objects via clean finite-state scan
    hit_lines: list[str] = []
    obj_intervals: list[tuple[int, int]] = []
    greenlines: list[tuple[float, float]] = []  # (time_ms, sv_mult)
    last_sv_mult = 1.0
    last_end_t = -1e9
    combo_len = 0

    i = 0
    while i < n:
        tok = int(tokens[i])
        t0 = float(slot_time_ms[i])
        if tok == TOK_EMPTY:
            i += 1
            continue

        # Enforce minimum physical separation from previous object end
        if t0 < last_end_t + min_obj_gap_ms and hit_lines:
            i += 1
            continue

        gap_ms = t0 - last_end_t
        # Clean osu! combo phrasing: never split a fast 1/4 stream mid-burst (<=155 ms)
        # and avoid back-to-back 1->1 combos unless separated by a clear phrase gap (>=650 ms).
        raw_nc = bool(new_combo[i] > 0)
        if not hit_lines or gap_ms >= 2000.0:
            is_nc = True
        elif gap_ms <= 155.0:
            is_nc = False
        elif raw_nc and (combo_len >= 3 or gap_ms >= 650.0):
            is_nc = True
        else:
            is_nc = False
        t0_i = int(round(t0))

        if tok == TOK_CIRCLE or tok in (TOK_SLIDER_BODY, TOK_SLIDER_REPEAT, TOK_SLIDER_TAIL):
            # Orphan body/tail without a head degrades cleanly into a circle only if it was SLIDER_TAIL? No, skip orphan body/tail!
            if tok != TOK_CIRCLE:
                i += 1
                continue
            type_flag = 5 if is_nc else 1
            hit_lines.append(f"256,192,{t0_i},{type_flag},0,0:0:0:0:")
            obj_intervals.append((t0_i, t0_i))
            last_end_t = t0
            combo_len = 1 if is_nc else combo_len + 1
            i += 1
            continue

        if tok == TOK_SPINNER:
            j = i + 1
            while j < n and int(tokens[j]) == TOK_SPINNER and (slot_time_ms[j] - t0) <= 12000.0:
                j += 1
            end_idx = j - 1
            t1 = float(slot_time_ms[end_idx])
            if t1 - t0 >= 1000.0:
                t1_i = int(round(t1))
                hit_lines.append(f"256,192,{t0_i},12,0,{t1_i},0:0:0:0:")
                obj_intervals.append((t0_i, t1_i))
                last_end_t = t1
                combo_len = 0
            i = j
            continue

        if tok == TOK_SLIDER_HEAD:
            # Scan forward through contiguous slider tokens until SLIDER_TAIL or interruption
            j = i + 1
            n_repeats = 0
            tail_idx = -1
            while j < n:
                tj = int(tokens[j])
                if tj == TOK_SLIDER_TAIL:
                    tail_idx = j
                    break
                elif tj == TOK_SLIDER_REPEAT:
                    n_repeats += 1
                    j += 1
                elif tj == TOK_SLIDER_BODY:
                    j += 1
                else:
                    # Interrupted by EMPTY / CIRCLE / another SLIDER_HEAD
                    if j > i + 1:
                        tail_idx = j - 1
                    break
                if (beat_pos[min(j, n - 1)] - beat_pos[i]) >= max_slider_span_beats * max(1, n_repeats + 1):
                    tail_idx = min(j, n - 1)
                    break

            if tail_idx <= i:
                # Zero-length slider -> clean circle
                type_flag = 5 if is_nc else 1
                hit_lines.append(f"256,192,{t0_i},{type_flag},0,0:0:0:0:")
                obj_intervals.append((t0_i, t0_i))
                last_end_t = t0
                combo_len = 1 if is_nc else combo_len + 1
                i += 1
                continue

            repeats = int(np.clip(1 + n_repeats, 1, 6))
            t1 = float(slot_time_ms[tail_idx])
            total_beats = max(1.0 / 24.0, float(beat_pos[tail_idx] - beat_pos[i]))
            span_beats = min(max_slider_span_beats, total_beats / float(repeats))
            # Reconcile actual end time if capped
            mpb = _active_beat_len(t0, rls)
            sv_mult = float(np.clip(math.exp(float(np.clip(sv_log[i], -0.8, 0.8))), 0.45, 2.25))
            # Quantize SV cleanly to 0.05 steps
            sv_mult = round(sv_mult * 20.0) / 20.0
            eff_sv = float(slider_multiplier) * sv_mult
            px_len = max(24.0, min(420.0, span_beats * 100.0 * eff_sv))
            # If pixel length got clamped, adjust sv_mult so duration stays exact
            req_sv = px_len / max(1e-3, span_beats * 100.0 * float(slider_multiplier))
            sv_mult = float(np.clip(round(req_sv * 20.0) / 20.0, 0.25, 4.0))
            px_len = span_beats * 100.0 * float(slider_multiplier) * sv_mult

            if abs(sv_mult - last_sv_mult) >= 0.04:
                greenlines.append((t0, sv_mult))
                last_sv_mult = sv_mult

            # Temporary valid linear anchor inside playfield (Stage 2 replaces all geometry)
            end_x = int(round(min(480.0, 128.0 + min(px_len, 320.0))))
            type_flag = 6 if is_nc else 2
            hit_lines.append(f"128,192,{t0_i},{type_flag},0,L|{end_x}:192,{repeats},{px_len:.2f}")
            actual_end_t = t0 + span_beats * mpb * repeats
            obj_intervals.append((t0_i, int(round(actual_end_t))))
            last_end_t = actual_end_t
            combo_len = 1 if is_nc else combo_len + 1
            i = tail_idx + 1
            continue

        i += 1

    # Merge redlines + SV greenlines sorted by timestamp
    tp_entries: list[tuple[float, int, str]] = []
    for off, mpb, meter in rls:
        tp_entries.append((off, 0, f"{off:.3f},{mpb:.12g},{meter},2,0,100,1,0"))
    for t_g, sv_m in greenlines:
        neg_val = -100.0 / max(0.1, sv_m)
        tp_entries.append((t_g, 1, f"{int(round(t_g))},{neg_val:.6f},4,2,0,100,0,0"))
    tp_entries.sort(key=lambda x: (x[0], x[1]))

    # Add break periods for long gaps >= 5000 ms
    event_lines: list[str] = []
    if background_filename:
        event_lines.append(f'0,0,"{background_filename}",0,0')
    for (s0, e0), (s1, _e1) in zip(obj_intervals, obj_intervals[1:]):
        if s1 - e0 >= 5000:
            event_lines.append(f"2,{e0 + 500},{s1 - 500}")

    preview_ms = obj_intervals[len(obj_intervals) // 3][0] if obj_intervals else 0
    title_u = title_unicode or title
    artist_u = artist_unicode or artist

    osu_text = "\n".join(
        [
            "osu file format v14",
            "",
            "[General]",
            f"AudioFilename: {audio_filename}",
            "AudioLeadIn: 0",
            f"PreviewTime: {preview_ms}",
            "Countdown: 0",
            "SampleSet: Soft",
            "StackLeniency: 0.7",
            "Mode: 0",
            "LetterboxInBreaks: 0",
            "WidescreenStoryboard: 0",
            "",
            "[Metadata]",
            f"Title:{title}",
            f"TitleUnicode:{title_u}",
            f"Artist:{artist}",
            f"ArtistUnicode:{artist_u}",
            f"Creator:{creator}",
            f"Version:{version}",
            "Source:",
            "Tags:mapperatorinator gen2 rhythm-conformer placement-dit",
            "BeatmapID:0",
            "BeatmapSetID:-1",
            "",
            "[Difficulty]",
            f"HPDrainRate:{hp_drain_rate:.1f}",
            f"CircleSize:{circle_size:.1f}",
            f"OverallDifficulty:{overall_difficulty:.1f}",
            f"ApproachRate:{approach_rate:.1f}",
            f"SliderMultiplier:{slider_multiplier:.2f}",
            f"SliderTickRate:{slider_tick_rate:.1f}",
            "",
            "[Events]",
            *event_lines,
            "",
            "[TimingPoints]",
            *[e[2] for e in tp_entries],
            "",
            "[HitObjects]",
            *hit_lines,
            "",
        ]
    )
    return osu_text, len(hit_lines)
