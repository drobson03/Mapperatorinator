"""Post-processing for generated timing: collapse red lines that don't move any beat."""
from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from slider import TimingPoint


def merge_redundant_redlines(
        timing_points: list[TimingPoint],
        marker_times: list[float],
        tolerance_ms: float = 8.0,
        bpm_tolerance: float = 0.02,
        end_ms: Optional[float] = None,
) -> list[TimingPoint]:
    """Collapse runs of generated red lines that share one beat grid into a single red line.

    The timing generators re-anchor every few bars: near-identical BPMs (184 -> 184.5 -> 184)
    to absorb drift from BPM rounding, octave flips (110 <-> 220) and noisy meter changes.
    Consecutive red lines whose BPMs are within ``bpm_tolerance`` of 1x or 2x the run's finest
    beat length are merged greedily while a single least-squares (offset, beat length) grid puts
    every generated beat marker inside the run within ``tolerance_ms``. The merged red line keeps
    the first member's meter and the octave covering most of the run. Inherited points are kept.
    """
    red = [tp for tp in timing_points if tp.parent is None and tp.ms_per_beat > 0]
    if len(red) < 2:
        return timing_points

    starts = [tp.offset.total_seconds() * 1000.0 for tp in red]
    markers = np.asarray(sorted(marker_times), dtype=float)
    final_end = end_ms if end_ms is not None else max(starts[-1], markers[-1] if len(markers) else 0.0) + 1.0

    def section_end(m):
        return starts[m + 1] if m + 1 < len(red) else final_end

    def fit(i, j):
        mpbs = [red[m].ms_per_beat for m in range(i, j + 1)]
        g0 = min(mpbs)
        ratios = []
        for mpb in mpbs:
            r = 2 if mpb / g0 > 1.5 else 1
            if abs(mpb / (g0 * r) - 1.0) > bpm_tolerance:
                return None
            ratios.append(r)
        lo, hi = starts[i], section_end(j)
        pts = markers[(markers >= lo - tolerance_ms) & (markers < hi - tolerance_ms)]
        pts = np.unique(np.concatenate([pts, np.asarray(starts[i:j + 1])]))
        keep = np.concatenate([[True], np.diff(pts) > g0 / 4])  # drop near-duplicate markers
        pts = pts[keep]
        if len(pts) < 3:
            return None
        ks = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(pts) / g0)))])
        g, a = np.polyfit(ks, pts, 1)
        if abs(g / g0 - 1.0) > bpm_tolerance or np.max(np.abs(a + g * ks - pts)) > tolerance_ms:
            return None
        # Re-anchor the offset on the grid point nearest the run's first red line.
        k0 = round((starts[i] - a) / g)
        durations = [max(0.0, section_end(m) - starts[m]) for m in range(i, j + 1)]
        return a + k0 * g, g, ratios, durations

    drop = set()
    i = 0
    while i < len(red):
        j = i
        best = None
        while j + 1 < len(red):
            result = fit(i, j + 1)
            if result is None:
                break
            best = result
            j += 1
        if best is not None:
            a, g, ratios, durations = best
            slow = sum(d for d, r in zip(durations, ratios) if r == 2)
            fast = sum(d for d, r in zip(durations, ratios) if r == 1)
            head = red[i]
            head.offset = timedelta(milliseconds=round(a))
            head.ms_per_beat = g * (2 if slow > fast else 1)
            drop.update(id(red[m]) for m in range(i + 1, j + 1))
        i = j + 1

    if not drop:
        return timing_points
    return [tp for tp in timing_points if id(tp) not in drop]
