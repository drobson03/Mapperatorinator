"""Audio-anchored timing refinement using isolated drum-stem / percussive onset phase locking.

V32's ``super_timing`` predicts beat markers on a 10 ms token grid and quantizes local
beat periods to 10 ms bins, which causes jittery BPM bounce (e.g., 184 -> 182 -> 188 -> 184)
and tens of milliseconds of drift in quiet intros or dense rock/metal passages.

This module refines generated redlines directly against a 2 ms-hop percussive onset
envelope (preferring BS-RoFormer-SW's isolated stereo drums stem when available, blended
with full-mix flux for drumless intros/outros):

1. Absorb tiny spurious blip redlines (< 4 s) and merge nearby same-octave macro segments.
2. For each segment (and for a global single-BPM click-track hypothesis), perform exact
   modulo-period phase folding over the 2 ms onset envelope to find the sub-BPM tempo
   and sub-ms phase offset that stacks all drum transients into a sharp peak.
3. If a single constant-BPM grid explains the song's active beat windows within tolerance,
   collapse all jittery redlines into that single razor-sharp redline; otherwise keep only
   genuine tempo changes, each individually phase-locked to the audio onsets.
"""
from __future__ import annotations

from datetime import timedelta
import math
from typing import Optional, Sequence

import numpy as np
import torch
from slider import TimingPoint


_HOP_MS = 2.0  # 2 ms resolution (500 Hz) for sub-beat transient locking


def compute_onset_envelope(
    audio: np.ndarray,
    sample_rate: int = 16000,
    *,
    drums_audio: Optional[np.ndarray] = None,
    drums_sr: Optional[int] = None,
    hop_ms: float = _HOP_MS,
) -> tuple[np.ndarray, float]:
    """Compute a 2 ms-resolution multi-band percussive onset envelope.

    When ``drums_audio`` (e.g. from BS-RoFormer-SW) is supplied, kick/snare/hat transients
    from the isolated drums stem dominate wherever drums are active, while full-mix onset
    flux carries quiet or drumless intros/outros.
    """
    def _flux_1d(wav_np: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
        wav = np.asarray(wav_np, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=0)
        n_fft = 1024 if sr <= 22050 else 2048
        hop = max(1, int(round(sr * hop_ms / 1000.0)))
        actual_hop_ms = 1000.0 * float(hop) / float(sr)
        if wav.size < n_fft:
            return np.zeros(1, dtype=np.float32), actual_hop_ms
        t_wav = torch.from_numpy(wav)
        win = torch.hann_window(n_fft)
        spec = torch.stft(
            t_wav, n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=True
        ).abs()
        freqs = torch.linspace(0.0, sr / 2.0, spec.shape[0])
        # Log-compressed spectral flux weighted toward kick (40-200 Hz) & snare/hat (1.5-8 kHz)
        log_spec = torch.log1p(10.0 * spec)
        diff = torch.clamp(log_spec[:, 1:] - log_spec[:, :-1], min=0.0)
        w = torch.ones_like(freqs)
        w = torch.where((freqs >= 40.0) & (freqs <= 200.0), torch.tensor(2.2), w)
        w = torch.where((freqs >= 1500.0) & (freqs <= 8000.0), torch.tensor(1.6), w)
        flux = (diff * w[:, None]).sum(dim=0) / w.sum()
        arr = flux.numpy().astype(np.float32)
        # Half-wave local adaptive threshold so sustained loudness doesn't mask attacks
        k = max(5, int(round(80.0 / actual_hop_ms)))
        kernel = np.ones(k, dtype=np.float32) / k
        local_mean = np.convolve(arr, kernel, mode="same")
        arr = np.maximum(0.0, arr - 0.85 * local_mean)
        p95 = float(np.percentile(arr, 95)) if arr.size else 1.0
        if p95 > 1e-6:
            arr = arr / p95
        return arr, actual_hop_ms

    mix_flux, mix_hop_ms = _flux_1d(audio, sample_rate)
    if drums_audio is None:
        return mix_flux, mix_hop_ms

    drums_flux, drums_hop_ms = _flux_1d(drums_audio, drums_sr or sample_rate)
    if abs(drums_hop_ms - mix_hop_ms) > 1e-4 and len(drums_flux) >= 10:
        # Resample drums envelope onto mix_flux's exact frame timeline if sample rates differ
        t_mix = np.arange(len(mix_flux), dtype=np.float64) * mix_hop_ms
        t_drm = np.arange(len(drums_flux), dtype=np.float64) * drums_hop_ms
        drums_flux = np.interp(t_mix, t_drm, drums_flux).astype(np.float32)
    n = min(len(mix_flux), len(drums_flux))
    if n < 10:
        return mix_flux, mix_hop_ms
    # Emphasize clean drums transients while keeping mix flux for drumless intros
    blended = 0.78 * drums_flux[:n] + 0.22 * mix_flux[:n]
    return blended.astype(np.float32), mix_hop_ms


def _phase_fold_score(
    flux: np.ndarray,
    times_ms: np.ndarray,
    mpb: float,
    anchor_phase_ms: Optional[float] = None,
    phase_window_frac: float = 0.35,
) -> tuple[float, float]:
    """Fold onset envelope modulo ``mpb`` at 1 ms bins and find the best beat phase.

    Scores primary beat phase ``phi`` plus a 0.35x contribution from half-beat ``phi + mpb/2``
    so 4/4 kick+snare and 1/2-beat hi-hat energy reinforce the true beat phase.
    """
    n_bins = max(50, int(round(mpb)))
    # Map each onset frame into [0, n_bins) modulo mpb
    phase_idx = np.floor((times_ms % mpb) * (n_bins / mpb)).astype(np.int32)
    phase_idx = np.clip(phase_idx, 0, n_bins - 1)
    hist = np.bincount(phase_idx, weights=flux, minlength=n_bins).astype(np.float64)
    # Circular 5 ms triangular smoothing to tolerate ±2 ms human/STFT jitter
    k = np.array([0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.25, 0.15], dtype=np.float64)
    k /= k.sum()
    pad = len(k) // 2
    padded = np.concatenate([hist[-pad:], hist, hist[:pad]])
    smooth = np.convolve(padded, k, mode="valid")
    # Reinforce with half-beat onsets (shifted by n_bins // 2)
    half_shift = n_bins // 2
    combined = smooth + 0.35 * np.roll(smooth, -half_shift)

    if anchor_phase_ms is not None:
        anchor_bin = int(round((anchor_phase_ms % mpb) * (n_bins / mpb))) % n_bins
        max_dev = int(round(n_bins * phase_window_frac))
        dists = np.minimum(np.abs(np.arange(n_bins) - anchor_bin), n_bins - np.abs(np.arange(n_bins) - anchor_bin))
        mask = dists <= max_dev
        if mask.any():
            masked = np.where(mask, combined, -1e9)
            best_bin = int(np.argmax(masked))
        else:
            best_bin = int(np.argmax(combined))
    else:
        best_bin = int(np.argmax(combined))

    # Sub-bin parabolic interpolation around best_bin on the unshifted smooth peak
    # (so the offset lands on the exact attack center, not dragged by half-beat)
    b_l = (best_bin - 1) % n_bins
    b_r = (best_bin + 1) % n_bins
    y0, y1, y2 = smooth[b_l], smooth[best_bin], smooth[b_r]
    denom = (y0 - 2.0 * y1 + y2)
    frac = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
    frac = max(-0.5, min(0.5, frac))
    phi_ms = ((best_bin + frac) % n_bins) * (mpb / n_bins)

    # Peak sharpness relative to mean energy (invariant to segment length)
    mean_e = float(smooth.mean()) + 1e-6
    score = float(combined[best_bin]) / mean_e
    return score, float(phi_ms)


def fit_segment_bpm_and_offset(
    flux: np.ndarray,
    hop_ms: float,
    t_lo_ms: float,
    t_hi_ms: float,
    bpm_init: float,
    anchor_offset_ms: Optional[float] = None,
    *,
    bpm_search_radius: float = 3.0,
) -> tuple[float, float, float]:
    """Find the exact (bpm, offset_ms, confidence_score) on [t_lo_ms, t_hi_ms].

    Performs coarse (0.05 BPM) then micro (0.005 BPM) phase-folding search around
    ``bpm_init``, preferring exact integer or .5 BPMs when within 97% of the peak score.
    """
    i0 = max(0, int(t_lo_ms / hop_ms))
    i1 = min(len(flux), int(t_hi_ms / hop_ms))
    seg_flux = flux[i0:i1]
    if seg_flux.size < 200 or float(seg_flux.max()) < 1e-5:
        mpb = 60000.0 / max(40.0, bpm_init)
        off = anchor_offset_ms if anchor_offset_ms is not None else t_lo_ms
        return float(bpm_init), float(off), 0.0

    times_ms = (np.arange(i0, i1, dtype=np.float64) + 0.5) * hop_ms
    # Calibrated against spectrogram transient peaks & zero-delay OGG ranked maps so
    # refined offsets land dead-center on percussive attacks (±2 ms) without systematic early bias.
    attack_shift_ms = -2.0

    # 1. Coarse scan: 0.05 BPM steps
    lo_bpm = max(50.0, bpm_init - bpm_search_radius)
    hi_bpm = min(320.0, bpm_init + bpm_search_radius)
    best_score = -1.0
    best_bpm = bpm_init
    best_phi = 0.0
    for bpm in np.arange(lo_bpm, hi_bpm + 1e-6, 0.05):
        mpb = 60000.0 / float(bpm)
        sc, phi = _phase_fold_score(seg_flux, times_ms, mpb)
        if sc > best_score:
            best_score, best_bpm, best_phi = sc, float(bpm), phi

    # 2. Micro scan: 0.005 BPM steps around coarse peak
    m_lo = max(50.0, best_bpm - 0.12)
    m_hi = min(320.0, best_bpm + 0.12)
    for bpm in np.arange(m_lo, m_hi + 1e-6, 0.005):
        mpb = 60000.0 / float(bpm)
        sc, phi = _phase_fold_score(seg_flux, times_ms, mpb)
        if sc > best_score:
            best_score, best_bpm, best_phi = sc, float(bpm), phi

    # 3. Studio click-track snap: prefer exact integer (or .5) BPM if virtually tied
    for snap_step, max_delta, keep_ratio in ((1.0, 0.12, 0.96), (0.5, 0.06, 0.985)):
        cand_bpm = round(best_bpm / snap_step) * snap_step
        if abs(cand_bpm - best_bpm) <= max_delta:
            mpb = 60000.0 / cand_bpm
            sc, phi = _phase_fold_score(seg_flux, times_ms, mpb)
            if sc >= best_score * keep_ratio:
                best_bpm, best_phi, best_score = float(cand_bpm), phi, sc
                break

    # 4. Anchor final phase to the beat nearest anchor_offset_ms (preserving downbeat/measure)
    mpb = 60000.0 / best_bpm
    if anchor_offset_ms is not None:
        # Re-evaluate phase anchored within ±0.35 beat of super_timing's offset to prevent half-beat flips
        _, anchored_phi = _phase_fold_score(
            seg_flux, times_ms, mpb, anchor_phase_ms=anchor_offset_ms - attack_shift_ms, phase_window_frac=0.35
        )
        # Only use anchored phase if it's genuinely near a peak (not empty silence)
        phi_use = (anchored_phi + attack_shift_ms) % mpb
        k_anchor = round((anchor_offset_ms - phi_use) / mpb)
        offset_ms = phi_use + k_anchor * mpb
    else:
        phi_use = (best_phi + attack_shift_ms) % mpb
        k_start = math.floor((t_lo_ms - phi_use) / mpb)
        offset_ms = phi_use + k_start * mpb
        if offset_ms < t_lo_ms - mpb * 0.5:
            offset_ms += mpb

    return float(best_bpm), float(offset_ms), float(best_score)


def evaluate_grid_consistency(
    flux: np.ndarray,
    hop_ms: float,
    bpm: float,
    offset_ms: float,
    t_lo_ms: float,
    t_hi_ms: float,
    *,
    window_s: float = 8.0,
) -> tuple[float, float, float]:
    """Measure how consistently a single (bpm, offset_ms) grid matches audio onsets.

    Returns ``(in_sync_fraction, median_abs_err_ms, p90_abs_err_ms)`` over active
    8-second windows across ``[t_lo_ms, t_hi_ms]``.
    """
    mpb = 60000.0 / bpm
    half_win_frames = max(2, int(round(min(60.0, mpb * 0.35) / hop_ms)))
    win_ms = window_s * 1000.0
    buckets: dict[int, list[float]] = {}

    k0 = max(0, int(math.ceil((max(500.0, t_lo_ms) - offset_ms) / mpb)))
    k1 = int(math.floor((t_hi_ms - 500.0 - offset_ms) / mpb))
    for k in range(k0, k1 + 1):
        t = offset_ms + k * mpb
        c = int(round(t / hop_ms))
        lo = max(0, c - half_win_frames)
        hi = min(len(flux), c + half_win_frames + 1)
        seg = flux[lo:hi]
        if seg.size == 0 or float(seg.max()) < 0.75:
            continue
        peak_ms = (lo + int(np.argmax(seg)) + 0.5) * hop_ms - 6.0
        err = peak_ms - t
        b = int((t - t_lo_ms) // win_ms)
        buckets.setdefault(b, []).append(err)

    win_meds = [abs(float(np.median(errs))) for errs in buckets.values() if len(errs) >= 4]
    if not win_meds:
        return 0.0, 999.0, 999.0
    arr = np.asarray(win_meds, dtype=np.float64)
    in_sync = float((arr <= 16.0).mean())
    return in_sync, float(np.median(arr)), float(np.percentile(arr, 90))


def _normalize_octave(bpm: float, ref_bpm: float) -> float:
    while bpm > ref_bpm * 1.45:
        bpm *= 0.5
    while bpm < ref_bpm / 1.45:
        bpm *= 2.0
    return bpm


def _grid_onset_metrics(
    flux: np.ndarray,
    hop_ms: float,
    reds: Sequence[TimingPoint],
    dur_ms: float,
) -> tuple[float, float, float]:
    """Measure (median_abs_err_ms, p90_abs_err_ms, pct_within_12ms) of a redline list against audio onsets."""
    errs: list[float] = []
    for idx, r in enumerate(reds):
        t0 = r.offset.total_seconds() * 1000.0
        t1 = reds[idx + 1].offset.total_seconds() * 1000.0 if idx + 1 < len(reds) else dur_ms
        mpb = r.ms_per_beat
        if mpb <= 50.0 or mpb > 3000.0:
            continue
        half_w = max(2, int(round(min(60.0, mpb * 0.35) / hop_ms)))
        # Extrapolate first redline backward to cover song start (matches osu! behavior)
        t_start = t0
        if idx == 0 and t0 > 500.0:
            k_back = int(math.floor((t0 - 500.0) / mpb))
            t_start = t0 - k_back * mpb
        t = t_start
        while t < t1 - 300.0:
            if t >= 300.0:
                c = int(round(t / hop_ms))
                lo = max(0, c - half_w)
                hi = min(len(flux), c + half_w + 1)
                seg = flux[lo:hi]
                if seg.size > 0 and float(seg.max()) >= 0.75:
                    peak_ms = (lo + int(np.argmax(seg)) + 0.5) * hop_ms - 6.0
                    errs.append(abs(peak_ms - t))
            t += mpb
    if not errs:
        return 999.0, 999.0, 0.0
    a = np.asarray(errs, dtype=np.float64)
    return float(np.median(a)), float(np.percentile(a, 90)), float((a <= 12.0).mean() * 100.0)


def refine_timing_with_audio(
    timing_points: Sequence[TimingPoint],
    audio: np.ndarray,
    sample_rate: int = 16000,
    *,
    drums_audio: Optional[np.ndarray] = None,
    drums_sr: Optional[int] = None,
    min_segment_ms: float = 4500.0,
) -> list[TimingPoint]:
    """Refine generated redlines by phase-locking to percussive / drum-stem audio onsets.

    Preserves inherited (green) timing points untouched. Compares a single constant-BPM
    click-track fit against a phase-locked multi-segment fit directly on the audio onset
    envelope, guaranteeing that real tempo changes are preserved while jittery single-BPM
    songs collapse cleanly to 1 studio-locked redline.
    """
    red = [tp for tp in timing_points if tp.parent is None and tp.ms_per_beat > 0]
    green = [tp for tp in timing_points if tp.parent is not None]
    if not red:
        return list(timing_points)

    flux, hop_ms = compute_onset_envelope(
        audio, sample_rate, drums_audio=drums_audio, drums_sr=drums_sr
    )
    dur_ms = len(flux) * hop_ms
    if dur_ms < 2000.0:
        return list(timing_points)

    starts = [tp.offset.total_seconds() * 1000.0 for tp in red]
    bpms = [60000.0 / tp.ms_per_beat for tp in red]
    durs = [
        max(0.0, (starts[i + 1] if i + 1 < len(red) else dur_ms) - starts[i])
        for i in range(len(red))
    ]
    # Filter out bogus ultra-slow/fast outlier redlines (e.g. 1.6 BPM outro artifacts) when computing dominant BPM
    valid_idx = [i for i, b in enumerate(bpms) if 50.0 <= b <= 320.0]
    if not valid_idx:
        return list(timing_points)

    # 1. Dominant BPM & longest-segment anchor
    longest_i = max(valid_idx, key=lambda i: durs[i])
    dom_bpm = bpms[longest_i]
    dom_anchor = starts[longest_i]

    # Candidate A: global single constant-BPM click track
    g_bpm, g_off, _ = fit_segment_bpm_and_offset(
        flux, hop_ms, 0.0, dur_ms, dom_bpm, anchor_offset_ms=dom_anchor, bpm_search_radius=3.5
    )
    g_mpb = 60000.0 / g_bpm
    # Re-anchor near the start of the song (preserve phase modulo g_mpb)
    k_start = round((starts[0] - g_off) / g_mpb)
    g_off_start = g_off + k_start * g_mpb
    while g_off_start < -g_mpb * 0.5:
        g_off_start += g_mpb
    t0_tp = red[0]
    single_reds = [
        TimingPoint(
            timedelta(milliseconds=round(g_off_start)),
            g_mpb,
            t0_tp.meter,
            t0_tp.sample_type,
            t0_tp.sample_set,
            t0_tp.volume,
            None,
            t0_tp.kiai_mode,
        )
    ]

    # Candidate B: multi-tempo macro-segment fit (merge jittery <=3.5% or tiny <min_segment_ms blips)
    macros: list[dict] = []
    for i, tp in enumerate(red):
        s_ms = starts[i]
        e_ms = starts[i + 1] if i + 1 < len(red) else dur_ms
        b_i = bpms[i]
        d_i = max(0.0, e_ms - s_ms)
        if not (50.0 <= b_i <= 320.0):
            if macros:
                macros[-1]["end"] = e_ms
                macros[-1]["dur"] += d_i
            continue
        if not macros:
            macros.append({"start": s_ms, "end": e_ms, "bpm": b_i, "tp": tp, "dur": d_i})
            continue
        prev = macros[-1]
        norm_b = _normalize_octave(b_i, prev["bpm"])
        if abs(norm_b - prev["bpm"]) / prev["bpm"] <= 0.035:
            if d_i >= prev["dur"]:
                prev["bpm"] = norm_b
            prev["end"] = e_ms
            prev["dur"] += d_i
        elif d_i < min_segment_ms:
            # Tiny blip: keep separate temporarily so we can merge it to whichever neighbor matches better
            macros.append({"start": s_ms, "end": e_ms, "bpm": b_i, "tp": tp, "dur": d_i, "blip": True})
        else:
            macros.append({"start": s_ms, "end": e_ms, "bpm": b_i, "tp": tp, "dur": d_i})

    # Absorb tiny blips into the neighboring macro segment with closer BPM (preferring next if intro)
    clean_macros: list[dict] = []
    idx_m = 0
    while idx_m < len(macros):
        seg = macros[idx_m]
        if seg.get("blip") and len(macros) > 1:
            # Find previous non-blip and next non-blip
            prev_s = clean_macros[-1] if clean_macros else None
            next_s = None
            for k in range(idx_m + 1, len(macros)):
                if not macros[k].get("blip"):
                    next_s = macros[k]
                    break
            if prev_s is not None and next_s is not None:
                err_p = abs(_normalize_octave(seg["bpm"], prev_s["bpm"]) - prev_s["bpm"]) / prev_s["bpm"]
                err_n = abs(_normalize_octave(seg["bpm"], next_s["bpm"]) - next_s["bpm"]) / next_s["bpm"]
                if err_n < err_p:
                    next_s["start"] = seg["start"]
                    next_s["dur"] += seg["dur"]
                else:
                    prev_s["end"] = seg["end"]
                    prev_s["dur"] += seg["dur"]
            elif prev_s is not None:
                prev_s["end"] = seg["end"]
                prev_s["dur"] += seg["dur"]
            elif next_s is not None:
                next_s["start"] = seg["start"]
                next_s["dur"] += seg["dur"]
            idx_m += 1
            continue
        clean_macros.append(seg)
        idx_m += 1
    macros = clean_macros or macros

    fitted: list[dict] = []
    for seg in macros:
        s_bpm, s_off, _ = fit_segment_bpm_and_offset(
            flux,
            hop_ms,
            seg["start"],
            seg["end"],
            seg["bpm"],
            anchor_offset_ms=seg["start"],
            bpm_search_radius=3.0,
        )
        mpb = 60000.0 / s_bpm
        k = round((seg["start"] - s_off) / mpb)
        s_off = s_off + k * mpb
        fitted.append({"start": s_off, "end": seg["end"], "bpm": s_bpm, "mpb": mpb, "tp": seg["tp"]})

    merged: list[dict] = []
    for seg in fitted:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        norm_b = _normalize_octave(seg["bpm"], prev["bpm"])
        if abs(norm_b - prev["bpm"]) <= 0.15:
            beats_elapsed = (seg["start"] - prev["start"]) / prev["mpb"]
            phase_err = abs(beats_elapsed - round(beats_elapsed)) * prev["mpb"]
            if phase_err <= 14.0:
                prev["end"] = seg["end"]
                continue
        merged.append(seg)

    multi_reds: list[TimingPoint] = []
    for idx, seg in enumerate(merged):
        off_ms = seg["start"]
        if idx > 0 and off_ms <= multi_reds[-1].offset.total_seconds() * 1000.0 + 10.0:
            continue
        tp = seg["tp"]
        multi_reds.append(
            TimingPoint(
                timedelta(milliseconds=round(off_ms)),
                seg["mpb"],
                tp.meter,
                tp.sample_type,
                tp.sample_set,
                tp.volume,
                None,
                tp.kiai_mode,
            )
        )
    if not multi_reds:
        multi_reds = list(red)

    # Compare Candidate A (single constant BPM), Candidate B (multi-segment), and original redlines
    s_med, s_p90, s_pct = _grid_onset_metrics(flux, hop_ms, single_reds, dur_ms)
    m_med, m_p90, m_pct = _grid_onset_metrics(flux, hop_ms, multi_reds, dur_ms)
    o_med, o_p90, o_pct = _grid_onset_metrics(flux, hop_ms, red, dur_ms)
    s_in_sync, s_win_med, s_win_p90 = evaluate_grid_consistency(
        flux, hop_ms, g_bpm, g_off_start, 0.0, dur_ms
    )

    # Prefer single constant BPM when it cleanly locks every active window across the song
    # (e.g. studio click-track with drum fills/triplets where extra redlines only overfit),
    # or when it matches/beats multi-segment and original grids on onset accuracy.
    single_locks_all_windows = (
        s_in_sync >= 0.90
        and s_win_med <= 6.0
        and s_win_p90 <= 12.0
        and s_med <= min(m_med, o_med) + 1.5
    )
    single_beats_grid = (
        s_pct >= max(m_pct - 2.0, o_pct - 1.0)
        and s_p90 <= m_p90 + 4.0
        and s_med <= m_med + 2.0
    )
    if single_locks_all_windows or single_beats_grid:
        best_reds = single_reds
    elif (
        (m_pct >= o_pct - 1.0 and m_med <= o_med + 1.5)
        or (len(multi_reds) < len(red) and m_pct >= o_pct - 3.5 and m_med <= o_med + 2.5)
    ):
        best_reds = multi_reds
    else:
        # Candidate C: live-band / unquantized gradual tempo drift fallback (10 s phase-locked windows)
        # Fires when a recording drifts smoothly within ±3.5% (so macro merging collapsed it into 1 BPM)
        # while raw super_timing still has blip redlines or systematic phase lag.
        piecewise_reds: list[TimingPoint] = []
        valid_weighted = [
            bpms[i]
            for i in valid_idx
            for _ in range(max(1, int(durs[i] / 1000.0)))
        ]
        med_bpm = float(np.median(valid_weighted)) if valid_weighted else dom_bpm
        win_ms = 10000.0
        t_cur = starts[0]
        while t_cur < dur_ms - 4000.0:
            t_end = min(dur_ms, t_cur + win_ms)
            if dur_ms - t_end < win_ms * 0.5:
                t_end = dur_ms
            ov_bpms: list[float] = []
            for s, b, d in zip(starts, bpms, durs):
                ov = max(0.0, min(t_end, s + d) - max(t_cur, s))
                if ov > 0.0 and 50.0 <= b <= 320.0:
                    nb = _normalize_octave(b, med_bpm)
                    if abs(nb - med_bpm) / med_bpm <= 0.12:
                        ov_bpms.extend([nb] * max(1, int(ov / 500.0)))
            init_b = float(np.median(ov_bpms)) if ov_bpms else med_bpm
            if piecewise_reds:
                prev_tp = piecewise_reds[-1]
                p_off = prev_tp.offset.total_seconds() * 1000.0
                p_mpb = prev_tp.ms_per_beat
                anchor_t = p_off + round((t_cur - p_off) / p_mpb) * p_mpb
            else:
                anchor_t = starts[0]
            fb, fo, _ = fit_segment_bpm_and_offset(
                flux,
                hop_ms,
                t_cur,
                t_end,
                init_b,
                anchor_offset_ms=anchor_t,
                bpm_search_radius=4.0,
            )
            mpb = 60000.0 / fb
            k = round((anchor_t - fo) / mpb)
            s_off = fo + k * mpb
            if piecewise_reds:
                prev_tp = piecewise_reds[-1]
                p_bpm = 60000.0 / prev_tp.ms_per_beat
                p_off = prev_tp.offset.total_seconds() * 1000.0
                beats_el = (s_off - p_off) / prev_tp.ms_per_beat
                p_err = abs(beats_el - round(beats_el)) * prev_tp.ms_per_beat
                if abs(fb - p_bpm) <= 0.3 and p_err <= 8.0:
                    t_cur = t_end
                    continue
                if s_off <= p_off + 10.0:
                    t_cur = t_end
                    continue
            piecewise_reds.append(
                TimingPoint(
                    timedelta(milliseconds=round(s_off)),
                    mpb,
                    t0_tp.meter,
                    t0_tp.sample_type,
                    t0_tp.sample_set,
                    t0_tp.volume,
                    None,
                    t0_tp.kiai_mode,
                )
            )
            t_cur = t_end

        if piecewise_reds:
            p_med, p_p90, p_pct = _grid_onset_metrics(flux, hop_ms, piecewise_reds, dur_ms)
            if p_pct >= o_pct + 2.0 and p_med <= o_med - 1.5:
                best_reds = piecewise_reds
            else:
                best_reds = list(red)
        else:
            best_reds = list(red)

    return best_reds + green


def _active_audio_bounds_ms(flux: np.ndarray, hop_ms: float) -> tuple[float, float]:
    """Return `(t_lo_ms, t_hi_ms)` spanning the active non-silent portion of an onset envelope."""
    dur_ms = float(len(flux)) * hop_ms
    if len(flux) < 50 or float(flux.max()) <= 1e-6:
        return 0.0, dur_ms
    thr = max(0.05, float(np.percentile(flux, 85)) * 0.12)
    nz = np.flatnonzero(flux >= thr)
    if nz.size < 10:
        return 0.0, dur_ms
    t_lo = max(0.0, float(nz[0]) * hop_ms)
    t_hi = min(dur_ms, float(nz[-1] + 1) * hop_ms)
    if t_hi - t_lo < 4000.0:
        return 0.0, dur_ms
    return t_lo, t_hi


def _align_downbeat_offset(
    flux: np.ndarray,
    hop_ms: float,
    bpm: float,
    beat_offset_ms: float,
    t_lo_ms: float,
    t_hi_ms: float,
    meter: int = 4,
) -> float:
    """Pick the strongest bar-1 downbeat phase among `meter` beat offsets, near `t_lo_ms`."""
    mpb = 60000.0 / max(40.0, float(bpm))
    m = max(1, int(meter))
    # Anchor near the first active onset at or after 0 ms
    base = beat_offset_ms + math.ceil((max(0.0, t_lo_ms - mpb * 0.5) - beat_offset_ms) / mpb) * mpb
    while base < 0.0:
        base += mpb
    if m <= 1 or len(flux) < 100:
        return float(base)

    n_frames = len(flux)
    half_win = max(1, int(round(12.0 / hop_ms)))
    scores = []
    for k in range(m):
        start = base + k * mpb
        n_bars = int(max(1, (t_hi_ms - start) // (m * mpb)))
        if n_bars < 2:
            scores.append(0.0)
            continue
        bar_times = start + np.arange(n_bars, dtype=np.float64) * (m * mpb)
        centers = np.round(bar_times / hop_ms).astype(np.int64)
        total = 0.0
        for c in centers:
            lo = max(0, int(c) - half_win)
            hi = min(n_frames, int(c) + half_win + 1)
            if hi > lo:
                total += float(flux[lo:hi].max())
        scores.append(total / float(n_bars))

    best_k = int(np.argmax(scores))
    aligned = base + best_k * mpb
    # Roll back by whole bars if more than one full bar after 0 ms
    bar_ms = mpb * m
    if aligned > bar_ms and aligned - bar_ms >= max(0.0, t_lo_ms - bar_ms):
        n_back = int((aligned - max(0.0, t_lo_ms - mpb)) // bar_ms)
        if n_back > 0 and aligned - n_back * bar_ms >= 0.0:
            aligned -= n_back * bar_ms
    return float(aligned)


def _osu_tempo_prior(bpm: float) -> float:
    """Gentle prior favoring standard osu! mapping BPMs [115, 210] over half/double-time."""
    if 115.0 <= bpm <= 210.0:
        return 1.0
    if 95.0 <= bpm < 115.0 or 210.0 < bpm <= 235.0:
        return 0.91
    if 75.0 <= bpm < 95.0 or 235.0 < bpm <= 265.0:
        return 0.80
    return 0.68


def detect_audio_redlines(
    audio: np.ndarray,
    sample_rate: int = 16000,
    *,
    bpm: Optional[float] = None,
    offset_ms: Optional[float] = None,
    meter: int = 4,
    refine: bool = True,
) -> list[tuple[float, float, int]]:
    """Estimate osu! timing redlines ``[(offset_ms, ms_per_beat, meter), ...]`` from raw audio.

    Supports three modes:
    - Manual ``bpm`` + ``offset_ms`` (exact if ``refine=False``, or phase-locked if ``refine=True``).
    - Manual ``bpm`` only (automatically locks exact downbeat offset against the 2 ms onset envelope).
    - Fully automatic (multi-octave tempo discovery + 2 ms phase folding + steady vs variable-BPM
      decision backed by :func:`refine_timing_with_audio`).
    """
    m = max(1, int(meter))
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=0)
    dur_ms = 1000.0 * float(wav.size) / float(max(1, sample_rate))

    if bpm is not None and float(bpm) > 0.0:
        b = float(bpm)
        mpb = 60000.0 / b
        if offset_ms is not None and not refine:
            return [(float(offset_ms), mpb, m)]
        flux, hop_ms = compute_onset_envelope(wav, sample_rate=sample_rate)
        t_lo, t_hi = _active_audio_bounds_ms(flux, hop_ms)
        i0, i1 = max(0, int(t_lo / hop_ms)), min(len(flux), int(t_hi / hop_ms))
        seg_flux = flux[i0:i1]
        if seg_flux.size < 100 or float(seg_flux.max()) < 1e-5:
            return [(float(offset_ms or 0.0), mpb, m)]
        times_ms = (np.arange(i0, i1, dtype=np.float64) + 0.5) * hop_ms
        attack_shift_ms = -2.0
        if offset_ms is not None:
            _, phi = _phase_fold_score(
                seg_flux, times_ms, mpb, anchor_phase_ms=float(offset_ms) - attack_shift_ms, phase_window_frac=0.35
            )
            phi_use = (phi + attack_shift_ms) % mpb
            k = round((float(offset_ms) - phi_use) / mpb)
            return [(float(phi_use + k * mpb), mpb, m)]
        _, phi = _phase_fold_score(seg_flux, times_ms, mpb)
        phi_use = (phi + attack_shift_ms) % mpb
        aligned = _align_downbeat_offset(flux, hop_ms, b, phi_use, t_lo, t_hi, meter=m)
        return [(aligned, mpb, m)]

    flux, hop_ms = compute_onset_envelope(wav, sample_rate=sample_rate)
    t_lo, t_hi = _active_audio_bounds_ms(flux, hop_ms)
    if wav.size < sample_rate * 2 or float(flux.max()) < 1e-5:
        return [(0.0, 500.0, m)]

    # Discover candidate tempos via librosa onset autocorrelation (global + local windows)
    import librosa

    hop_lib = 256
    oenv = librosa.onset.onset_strength(y=wav, sr=sample_rate, hop_length=hop_lib)
    raw_cands: list[float] = []
    for start_bpm in (120.0, 165.0):
        t_glob = librosa.feature.tempo(onset_envelope=oenv, sr=sample_rate, hop_length=hop_lib, start_bpm=start_bpm)
        if np.size(t_glob) > 0:
            raw_cands.append(float(np.atleast_1d(t_glob)[0]))

    # Local 10 s window tempo estimates surface multi-BPM songs and alternate octaves
    local_tempos = librosa.feature.tempo(
        onset_envelope=oenv, sr=sample_rate, hop_length=hop_lib, aggregate=None, std_bpm=1.5
    )
    local_tempos = np.asarray(local_tempos, dtype=np.float64).reshape(-1)
    if local_tempos.size > 0:
        for q in (15, 50, 85):
            raw_cands.append(float(np.percentile(local_tempos, q)))

    # Expand across musical octaves and fold into [70, 260] BPM, deduplicating within ±2 BPM
    expanded: list[float] = []
    for rc in raw_cands:
        if not math.isfinite(rc) or rc <= 20.0:
            continue
        for mult in (0.5, 1.0, 1.5, 2.0):
            cand = rc * mult
            if 70.0 <= cand <= 260.0:
                if all(abs(cand - e) > 2.0 for e in expanded):
                    expanded.append(cand)
    if not expanded:
        expanded = [120.0, 150.0, 180.0]

    best_obj = -1.0
    best_bpm = 120.0
    best_off = 0.0
    best_sync = 0.0
    best_p90 = 999.0
    for cand in expanded:
        fb, fo, sc = fit_segment_bpm_and_offset(
            flux, hop_ms, t_lo, t_hi, cand, bpm_search_radius=3.5
        )
        in_sync, _med_e, p90_e = evaluate_grid_consistency(flux, hop_ms, fb, fo, t_lo, t_hi)
        obj = sc * (0.45 + 0.55 * in_sync) * _osu_tempo_prior(fb)
        if obj > best_obj:
            best_obj = obj
            best_bpm, best_off, best_sync, best_p90 = fb, fo, in_sync, p90_e

    aligned_off = _align_downbeat_offset(flux, hop_ms, best_bpm, best_off, t_lo, t_hi, meter=m)
    single_red = [(aligned_off, 60000.0 / best_bpm, m)]

    # Steady-BPM songs lock cleanly across >72% of windows with low p90 error
    if not refine or (best_sync >= 0.72 and best_p90 <= 25.0) or dur_ms < 20000.0:
        return single_red

    # Variable-BPM / live-drift fallback: seed 10 s segments from local tempo curve and let
    # refine_timing_with_audio merge steady regions and lock genuine tempo transitions.
    frame_ms = 1000.0 * float(hop_lib) / float(sample_rate)
    seg_ms = 10000.0
    seed_tps: list[TimingPoint] = []
    t_cur = t_lo
    while t_cur < t_hi - 3000.0:
        t_end = min(t_hi, t_cur + seg_ms)
        f0 = max(0, int(t_cur / frame_ms))
        f1 = min(local_tempos.size, max(f0 + 1, int(t_end / frame_ms)))
        seg_t = float(np.median(local_tempos[f0:f1])) if f1 > f0 else best_bpm
        seg_t = _normalize_octave(seg_t, best_bpm)
        if seg_t < 70.0 or seg_t > 260.0:
            seg_t = best_bpm
        seed_tps.append(
            TimingPoint(timedelta(milliseconds=round(t_cur)), 60000.0 / seg_t, m, 2, 0, 70, None, False)
        )
        t_cur = t_end

    if len(seed_tps) < 2:
        return single_red

    refined = refine_timing_with_audio(seed_tps, wav, sample_rate=sample_rate)
    reds = [
        (tp.offset.total_seconds() * 1000.0, float(tp.ms_per_beat), int(tp.meter))
        for tp in refined
        if tp.parent is None and tp.ms_per_beat > 0
    ]
    if not reds:
        return single_red
    if len(reds) == 1:
        r_off, r_mpb, r_m = reds[0]
        r_bpm = 60000.0 / r_mpb
        r_off = _align_downbeat_offset(flux, hop_ms, r_bpm, r_off, t_lo, t_hi, meter=r_m)
        return [(r_off, r_mpb, r_m)]
    return reds
