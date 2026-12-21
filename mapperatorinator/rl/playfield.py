"""Decode V32 osu!standard MAP tokens into hit starts and renderable playfield objects."""
import numpy as np

from mapperatorinator.event import ContextType, EventType as E

_ANCHOR_CODES = {
    E.BEZIER_ANCHOR: "B",
    E.PERFECT_ANCHOR: "P",
    E.CATMULL_ANCHOR: "C",
    E.RED_ANCHOR: "B",
}


def map_events(ids, tokenizer):
    """Yield decoded events up to the MAP/sequence EOS; undecodable tokens yield None."""
    stops = (tokenizer.context_eos[ContextType.MAP], tokenizer.eos_id)
    for token in ids:
        if token in stops:
            return
        try:
            yield tokenizer.decode(token)
        except ValueError:
            yield None


class PositionDecoder:
    """Map POS / POS_REFINE token values to playfield coordinates."""

    def __init__(self, data):
        self.data = data
        self.x0, x1, self.y0, _ = data.position_range
        self.precision = data.position_precision
        self.width = (x1 - self.x0) // self.precision + 1

    def pos(self, value):
        p = self.precision
        return self.x0 + value % self.width * p, self.y0 + value // self.width * p

    def refine(self, pos, value):
        r = self.data.position_refinement
        n = self.precision // r
        return pos[0] + value % n * r, pos[1] + value // n * r


def _bezier_segment(pts, steps=16):
    pts = np.asarray(pts, dtype=float)
    if len(pts) <= 1:
        return pts
    if len(pts) == 2:
        ts = np.linspace(0.0, 1.0, max(2, steps))[:, None]
        return pts[0] * (1.0 - ts) + pts[1] * ts
    ts = np.linspace(0.0, 1.0, max(2, steps))
    out = np.empty((len(ts), 2), dtype=float)
    for idx, t in enumerate(ts):
        work = pts.copy()
        for k in range(len(pts) - 1, 0, -1):
            work[:k] = work[:k] * (1.0 - t) + work[1:k + 1] * t
        out[idx] = work[0]
    return out


def _circular_arc(pts, steps=24):
    a, b, c = np.asarray(pts[0], float), np.asarray(pts[1], float), np.asarray(pts[2], float)
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-4:
        return _bezier_segment(pts, steps=steps)
    a2, b2, c2 = np.dot(a, a), np.dot(b, b), np.dot(c, c)
    ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d
    uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d
    center = np.array([ux, uy])
    r = float(np.linalg.norm(a - center))
    ang_a = float(np.arctan2(a[1] - uy, a[0] - ux))
    ang_b = float(np.arctan2(b[1] - uy, b[0] - ux))
    ang_c = float(np.arctan2(c[1] - uy, c[0] - ux))
    # Choose the arc direction from a to c that passes through b.
    def norm_delta(src, dst):
        return (dst - src) % (2.0 * np.pi)
    if norm_delta(ang_a, ang_b) <= norm_delta(ang_a, ang_c):
        span = norm_delta(ang_a, ang_c)
    else:
        span = norm_delta(ang_a, ang_c) - 2.0 * np.pi
    angles = ang_a + np.linspace(0.0, span, max(2, steps))
    return np.stack([ux + r * np.cos(angles), uy + r * np.sin(angles)], axis=1)


def _resample_polyline(poly, num_samples=24):
    if len(poly) < 2:
        return poly
    diffs = np.diff(poly, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    if total <= 1e-4:
        return poly[:1]
    targets = np.linspace(0.0, total, num_samples + 1)
    xs = np.interp(targets, cum, poly[:, 0])
    ys = np.interp(targets, cum, poly[:, 1])
    return np.stack([xs, ys], axis=1)


def _sample_slider_curve(curve_code, control_points, num_samples=24):
    pts = np.asarray(control_points, dtype=float)
    if len(pts) < 2:
        return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]
    if curve_code == "P" and len(pts) == 3:
        poly = _circular_arc(pts, steps=num_samples + 1)
    elif curve_code == "L":
        poly = pts
    else:
        # Split on duplicate (red) anchors for multi-segment Bezier paths.
        segments = []
        start = 0
        for i in range(1, len(pts)):
            if np.allclose(pts[i], pts[i - 1]):
                if i - start >= 2:
                    segments.append(_bezier_segment(pts[start:i], steps=16))
                start = i
        if len(pts) - start >= 2:
            segments.append(_bezier_segment(pts[start:], steps=16))
        poly = np.vstack(segments) if segments else pts
    resampled = _resample_polyline(poly, num_samples=num_samples)
    return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in resampled]


def decode_playfield(ids, tokenizer, data):
    """Decode V32 types-last tokens into full playfield objects (circles, sliders, spinners)."""
    positions = PositionDecoder(data)
    time = None
    pos = None
    new_combo = False
    slider = None
    spinner_start = None
    objects = []
    errors = 0

    def flush_incomplete_slider():
        nonlocal slider, errors
        if slider is not None:
            errors += 1
            # Still render head as circle fallback so partial truncations at window end stay visible.
            if slider["anchors"]:
                pts = [(slider["x"], slider["y"])] + [(a[1], a[2]) for a in slider["anchors"]]
                curve = _sample_slider_curve(slider["anchors"][0][0], pts)
                end_ms = slider["last_anchor_ms"] or (slider["ms"] + 250)
                objects.append({
                    "kind": "slider",
                    "ms": slider["ms"],
                    "end_ms": max(slider["ms"] + 50, end_ms),
                    "x": slider["x"],
                    "y": slider["y"],
                    "slides": 1,
                    "new_combo": slider["new_combo"],
                    "curve": curve,
                })
            else:
                objects.append({
                    "kind": "circle",
                    "ms": slider["ms"],
                    "end_ms": slider["ms"],
                    "x": slider["x"],
                    "y": slider["y"],
                    "new_combo": slider["new_combo"],
                })
            slider = None

    for event in map_events(ids, tokenizer):
        if event is None:
            errors += 1
            continue
        et = event.type
        val = event.value
        if et == E.TIME_SHIFT:
            time = val * 10
        elif et == E.POS:
            pos = positions.pos(val)
        elif et == E.POS_REFINE and pos is not None:
            pos = positions.refine(pos, val)
        elif et == E.NEW_COMBO:
            new_combo = True
        elif et == E.CIRCLE:
            flush_incomplete_slider()
            if time is None or pos is None:
                errors += 1
            else:
                objects.append({
                    "kind": "circle",
                    "ms": time,
                    "end_ms": time,
                    "x": pos[0],
                    "y": pos[1],
                    "new_combo": new_combo,
                })
            time = pos = None
            new_combo = False
        elif et == E.SLIDER_HEAD:
            flush_incomplete_slider()
            if time is None or pos is None:
                errors += 1
            else:
                slider = {
                    "ms": time,
                    "x": pos[0],
                    "y": pos[1],
                    "new_combo": new_combo,
                    "anchors": [],
                    "last_anchor_ms": None,
                }
            time = pos = None
            new_combo = False
        elif et in (E.BEZIER_ANCHOR, E.PERFECT_ANCHOR, E.CATMULL_ANCHOR, E.RED_ANCHOR):
            if slider is not None and pos is not None:
                slider["anchors"].append((_ANCHOR_CODES[et], pos[0], pos[1]))
                if et == E.RED_ANCHOR:
                    slider["anchors"].append(("B", pos[0], pos[1]))
            else:
                errors += 1
            pos = None
        elif et == E.LAST_ANCHOR:
            if slider is not None:
                if pos is not None and slider["last_anchor_ms"] is None:
                    slider["anchors"].append(("B", pos[0], pos[1]))
                if time is not None:
                    slider["last_anchor_ms"] = time
            else:
                errors += 1
            time = pos = None
        elif et == E.SLIDER_END:
            if slider is not None and time is not None:
                anchors = slider["anchors"]
                if not anchors and pos is not None:
                    anchors = [("L", pos[0], pos[1])]
                if anchors:
                    pts = [(slider["x"], slider["y"])] + [(a[1], a[2]) for a in anchors]
                    curve = _sample_slider_curve(anchors[0][0], pts)
                    total_dur = max(50, time - slider["ms"])
                    span_dur = (slider["last_anchor_ms"] - slider["ms"]) if slider["last_anchor_ms"] else total_dur
                    slides = max(1, int(round(total_dur / max(20, span_dur)))) if span_dur > 0 else 1
                    objects.append({
                        "kind": "slider",
                        "ms": slider["ms"],
                        "end_ms": max(slider["ms"] + 50, time),
                        "x": slider["x"],
                        "y": slider["y"],
                        "slides": min(slides, 16),
                        "new_combo": slider["new_combo"],
                        "curve": curve,
                    })
                else:
                    errors += 1
                slider = None
            else:
                errors += 1
            time = pos = None
        elif et == E.SPINNER:
            flush_incomplete_slider()
            if time is not None:
                spinner_start = (time, new_combo)
            else:
                errors += 1
            time = pos = None
            new_combo = False
        elif et == E.SPINNER_END:
            if spinner_start is not None and time is not None:
                objects.append({
                    "kind": "spinner",
                    "ms": spinner_start[0],
                    "end_ms": max(spinner_start[0] + 100, time),
                    "x": 256,
                    "y": 192,
                    "new_combo": spinner_start[1],
                })
                spinner_start = None
            else:
                errors += 1
            time = pos = None

    flush_incomplete_slider()
    return objects, errors
