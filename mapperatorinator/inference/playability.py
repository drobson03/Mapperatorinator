"""Decode-time playability guardrails and window-level Best-of-K physics verifier.

Two complementary layers that eliminate inhuman / physically unplayable V32 patterns
(slider-tail 1/4-beat teleports, sudden 7-8* cross-screen jump walls, fast 180-deg
snapbacks, extreme buzz-sliders, and off-screen slider curves) without altering V32's
weights or hurting CUDA-graph decode throughput:

1. ``PlayabilityGuardrail``: lightweight O(B)-per-step state tracker & soft logit bias
   over TIME_SHIFT and POS tokens inside ``compiled_decode`` / ``model_generate``.
   Uses finite negative biases (never hard -inf across a category) so sampling can
   never deadlock or produce NaNs.
2. ``score_window_candidates``: fast exact-geometry window verifier used when
   ``window_candidates > 1`` to score K batched continuations combined with the
   recent lookback history before committing the winning phrase into lookback.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

from mapperatorinator.event import ContextType, Event, EventType as E, MILISECONDS_PER_STEP
from mapperatorinator.rl.playfield import PositionDecoder, _sample_slider_curve

_ANCHOR_CODES = {
    E.BEZIER_ANCHOR: "B",
    E.PERFECT_ANCHOR: "P",
    E.CATMULL_ANCHOR: "C",
    E.RED_ANCHOR: "B",
}

_PLAYFIELD_W = 512.0
_PLAYFIELD_H = 384.0


def _sr_scale(target_sr: float | None) -> float:
    sr = 5.5 if (target_sr is None or not math.isfinite(target_sr) or target_sr <= 0) else float(target_sr)
    return max(0.55, min(1.8, sr / 5.5))


class PlayabilityGuardrail:
    """Online per-row state tracker and soft logit guardrail for MAP decoding.

    V32 emits MAP events in types-last order:
        TIME_SHIFT -> [SNAPPING] -> POS -> [POS_REFINE] -> ... -> CIRCLE | SLIDER_HEAD
        (anchors...) -> LAST_ANCHOR -> TIME_SHIFT -> SLIDER_END

    Because TIME_SHIFT precedes POS, at the exact step the decoder samples POS we
    already know the candidate timestamp ``cur_time_ms`` as well as the previous
    completed object's true end ``(prev_end_t, prev_end_x, prev_end_y)`` (including
    slider tails). That lets us softly suppress physically impossible jumps and
    off-screen anchors before they are sampled.
    """

    def __init__(
        self,
        tokenizer,
        data_cfg,
        device: torch.device,
        *,
        target_sr: float | None = 5.5,
        circle_size: float | None = 4.0,
    ):
        self.tokenizer = tokenizer
        self.device = device
        self.scale = _sr_scale(target_sr)
        cs = 4.0 if (circle_size is None or not math.isfinite(circle_size)) else float(circle_size)
        self.radius = max(12.0, 54.4 - 4.48 * cs)

        self.ts_start = tokenizer.event_start[E.TIME_SHIFT]
        self.ts_end = tokenizer.event_end[E.TIME_SHIFT]
        self.n_ts = self.ts_end - self.ts_start
        self.ts_ms_grid = torch.arange(self.n_ts, device=device, dtype=torch.float32) * float(MILISECONDS_PER_STEP)

        self.has_pos = E.POS in tokenizer.event_start
        if self.has_pos:
            self.pos_start = tokenizer.event_start[E.POS]
            self.pos_end = tokenizer.event_end[E.POS]
            self.n_pos = self.pos_end - self.pos_start
            self.pos_dec = PositionDecoder(data_cfg)
            p = float(self.pos_dec.precision)
            xs = []
            ys = []
            head_oob = []
            anchor_oob = []
            for v in range(self.n_pos):
                x0, y0 = self.pos_dec.pos(v)
                cx = x0 + 0.5 * p
                cy = y0 + 0.5 * p
                xs.append(cx)
                ys.append(cy)
                # Cell top-left covers [x0, x0 + p); valid playfield heads have cell inside [0..512, 0..384]
                head_oob.append(x0 < 0 or (x0 + p) > _PLAYFIELD_W + 1e-3 or y0 < 0 or (y0 + p) > _PLAYFIELD_H + 1e-3)
                # Allow 1 cell margin around the playfield for curved Bezier control points
                anchor_oob.append(x0 < -p or x0 > _PLAYFIELD_W or y0 < -p or y0 > _PLAYFIELD_H)
            self.pos_x = torch.tensor(xs, device=device, dtype=torch.float32)
            self.pos_y = torch.tensor(ys, device=device, dtype=torch.float32)
            self.head_oob = torch.tensor(head_oob, device=device, dtype=torch.bool)
            self.anchor_oob = torch.tensor(anchor_oob, device=device, dtype=torch.bool)
            self.pos_x_cpu = xs
            self.pos_y_cpu = ys
        else:
            self.pos_start = self.pos_end = self.n_pos = 0
            self.pos_dec = None

        self.has_refine = E.POS_REFINE in tokenizer.event_start
        self.ref_start = tokenizer.event_start[E.POS_REFINE] if self.has_refine else -1
        self.ref_end = tokenizer.event_end[E.POS_REFINE] if self.has_refine else -1

        def _single_id(et: E) -> int:
            return tokenizer.event_start[et] if et in tokenizer.event_start else -1

        self.id_circle = _single_id(E.CIRCLE)
        self.id_slider_head = _single_id(E.SLIDER_HEAD)
        self.id_slider_end = _single_id(E.SLIDER_END)
        self.id_last_anchor = _single_id(E.LAST_ANCHOR)
        self.id_spinner = _single_id(E.SPINNER)
        self.id_spinner_end = _single_id(E.SPINNER_END)
        self.anchor_ids = {
            _single_id(et) for et in (E.BEZIER_ANCHOR, E.PERFECT_ANCHOR, E.CATMULL_ANCHOR, E.RED_ANCHOR)
            if et in tokenizer.event_start
        }
        self.map_sos_id = tokenizer.context_sos.get(ContextType.MAP, -1)
        self.other_sos_ids = {
            tid for ct, tid in getattr(tokenizer, "context_sos", {}).items() if ct != ContextType.MAP
        }
        self.other_sos_ids.add(tokenizer.sos_id)

        self._rows: list[dict] = []
        self._window_snap_bias: torch.Tensor | None = None

    def set_window_timing(self, frame_time_ms: float, timing_points: Sequence | None) -> None:
        """Precompute a soft redline beat-snap logit bias over TIME_SHIFT for this window.

        Gently boosts 1/1, 1/2, 1/4 (and 1/3, 1/6) beat ticks and softly penalizes
        off-grid timestamps so V32's 10 ms TIME_SHIFT tokens stay tightly snapped.
        """
        if not timing_points:
            self._window_snap_bias = None
            return
        reds = [tp for tp in timing_points if getattr(tp, "parent", None) is None and getattr(tp, "ms_per_beat", 0) > 50]
        if not reds:
            self._window_snap_bias = None
            return
        reds.sort(key=lambda tp: tp.offset.total_seconds())
        bias = np.full(self.n_ts, -1.2, dtype=np.float32)
        # Note: Processor._decode adds +5 ms half-step de-biasing to TIME_SHIFT tokens
        abs_ms = frame_time_ms + np.arange(self.n_ts, dtype=np.float64) * float(MILISECONDS_PER_STEP) + 5.0
        for idx, tp in enumerate(reds):
            t0 = tp.offset.total_seconds() * 1000.0
            t1 = reds[idx + 1].offset.total_seconds() * 1000.0 if idx + 1 < len(reds) else float("inf")
            mpb = float(tp.ms_per_beat)
            mask = (abs_ms >= (t0 - 15.0 if idx > 0 else -1e9)) & (abs_ms < t1 + 15.0)
            if not mask.any():
                continue
            rel = (abs_ms[mask] - t0) / mpb
            # Distance (ms) to nearest 1/4 beat and 1/6 beat tick
            err_4 = np.abs(rel * 4.0 - np.round(rel * 4.0)) * (mpb / 4.0)
            err_6 = np.abs(rel * 6.0 - np.round(rel * 6.0)) * (mpb / 6.0)
            b_seg = np.full(int(mask.sum()), -1.2, dtype=np.float32)
            b_seg = np.where(err_6 <= 7.0, 0.25, b_seg)
            b_seg = np.where(err_4 <= 7.0, 0.75, b_seg)
            b_seg = np.where((err_4 > 7.0) & (err_4 <= 12.0), 0.0, b_seg)
            bias[mask] = np.maximum(bias[mask], b_seg)
        self._window_snap_bias = torch.from_numpy(bias).to(self.device)

    def _new_row_state(self) -> dict:
        return {
            "in_map": True,
            "cur_t": -1.0,
            "cur_pos": None,  # (x, y) float
            "has_prev": False,
            "prev_head_t": -1.0,
            "prev_end_t": -1.0,
            "prev_head_x": 256.0,
            "prev_head_y": 192.0,
            "prev_end_x": 256.0,
            "prev_end_y": 192.0,
            "prev_was_slider": False,
            "has_prev2": False,
            "prev2_end_x": 256.0,
            "prev2_end_y": 192.0,
            "in_slider": False,
            "slider_head_t": -1.0,
            "slider_head_x": 256.0,
            "slider_head_y": 192.0,
            "slider_last_x": 256.0,
            "slider_last_y": 192.0,
            "slider_span_t": -1.0,
            "slider_has_anchor": False,
        }

    def _step_row(self, st: dict, tok: int) -> None:
        if tok == self.map_sos_id:
            st["in_map"] = True
            st["cur_t"] = -1.0
            st["cur_pos"] = None
            st["in_slider"] = False
            return
        if tok in self.other_sos_ids:
            st["in_map"] = False
            st["cur_t"] = -1.0
            st["cur_pos"] = None
            st["in_slider"] = False
            return
        if not st["in_map"]:
            return

        if self.ts_start <= tok < self.ts_end:
            st["cur_t"] = float(tok - self.ts_start) * float(MILISECONDS_PER_STEP)
        elif self.has_pos and self.pos_start <= tok < self.pos_end:
            v = tok - self.pos_start
            x0, y0 = self.pos_dec.pos(v)
            st["cur_pos"] = (float(x0), float(y0))
        elif self.has_refine and self.ref_start <= tok < self.ref_end and st["cur_pos"] is not None:
            v = tok - self.ref_start
            rx, ry = self.pos_dec.refine(st["cur_pos"], v)
            st["cur_pos"] = (float(rx), float(ry))
        elif tok == self.id_circle:
            st["in_slider"] = False
            if st["cur_t"] >= 0 and st["cur_pos"] is not None:
                if st["has_prev"]:
                    st["has_prev2"] = True
                    st["prev2_end_x"] = st["prev_end_x"]
                    st["prev2_end_y"] = st["prev_end_y"]
                st["has_prev"] = True
                st["prev_head_t"] = st["cur_t"]
                st["prev_end_t"] = st["cur_t"]
                st["prev_head_x"], st["prev_head_y"] = st["cur_pos"]
                st["prev_end_x"], st["prev_end_y"] = st["cur_pos"]
                st["prev_was_slider"] = False
            st["cur_pos"] = None
        elif tok == self.id_slider_head:
            if st["cur_t"] >= 0 and st["cur_pos"] is not None:
                st["in_slider"] = True
                st["slider_head_t"] = st["cur_t"]
                st["slider_head_x"], st["slider_head_y"] = st["cur_pos"]
                st["slider_last_x"], st["slider_last_y"] = st["cur_pos"]
                st["slider_span_t"] = -1.0
                st["slider_has_anchor"] = False
            st["cur_pos"] = None
        elif tok in self.anchor_ids:
            if st["in_slider"] and st["cur_pos"] is not None:
                st["slider_last_x"], st["slider_last_y"] = st["cur_pos"]
                st["slider_has_anchor"] = True
            st["cur_pos"] = None
        elif tok == self.id_last_anchor:
            if st["in_slider"]:
                if st["cur_pos"] is not None and st["slider_span_t"] < 0:
                    st["slider_last_x"], st["slider_last_y"] = st["cur_pos"]
                    st["slider_has_anchor"] = True
                if st["cur_t"] >= 0:
                    st["slider_span_t"] = st["cur_t"]
            st["cur_pos"] = None
        elif tok == self.id_slider_end:
            if st["in_slider"]:
                end_t = st["cur_t"] if st["cur_t"] >= st["slider_head_t"] else (st["slider_head_t"] + 150.0)
                span_dur = (
                    st["slider_span_t"] - st["slider_head_t"]
                    if st["slider_span_t"] > st["slider_head_t"]
                    else (end_t - st["slider_head_t"])
                )
                slides = max(1, int(round((end_t - st["slider_head_t"]) / max(20.0, span_dur))))
                if slides % 2 == 1 and st["slider_has_anchor"]:
                    ex, ey = st["slider_last_x"], st["slider_last_y"]
                else:
                    ex, ey = st["slider_head_x"], st["slider_head_y"]
                if st["has_prev"]:
                    st["has_prev2"] = True
                    st["prev2_end_x"] = st["prev_end_x"]
                    st["prev2_end_y"] = st["prev_end_y"]
                st["has_prev"] = True
                st["prev_head_t"] = st["slider_head_t"]
                st["prev_end_t"] = end_t
                st["prev_head_x"], st["prev_head_y"] = st["slider_head_x"], st["slider_head_y"]
                st["prev_end_x"], st["prev_end_y"] = ex, ey
                st["prev_was_slider"] = True
                st["in_slider"] = False
            st["cur_pos"] = None
        elif tok == self.id_spinner or tok == self.id_spinner_end:
            st["in_slider"] = False
            st["cur_pos"] = None

    def init_from_prompt(self, input_ids: torch.Tensor) -> "PlayabilityGuardrail":
        rows = input_ids.detach().cpu().tolist()
        self._rows = []
        for seq in rows:
            st = self._new_row_state()
            # Prompts often contain TIMING before MAP; if MAP SOS exists, let it toggle in_map
            if self.map_sos_id != -1 and self.map_sos_id in seq:
                st["in_map"] = False
            for tok in seq:
                self._step_row(st, int(tok))
            self._rows.append(st)
        return self

    def update(self, next_token: torch.Tensor) -> None:
        toks = next_token.detach().reshape(-1).cpu().tolist()
        for st, tok in zip(self._rows, toks):
            self._step_row(st, int(tok))

    def apply(self, scores: torch.Tensor) -> torch.Tensor:
        """Apply soft physics guardrails to TIME_SHIFT and POS logits in place."""
        s = self.scale
        min_hd_dt = 60.0 / s
        min_gap_after_slider = 20.0
        for row_idx, st in enumerate(self._rows):
            if not st["in_map"]:
                continue

            # 1. TIME_SHIFT guardrails
            ts_slice = scores[row_idx, self.ts_start:self.ts_end]
            if self._window_snap_bias is not None:
                ts_slice += self._window_snap_bias
            if st["in_slider"]:
                head_t = st["slider_head_t"]
                if head_t >= 0:
                    # Prevent absurdly long sliders (> 3.8s) and >5-repeat short buzz sliders
                    max_end_t = head_t + 3800.0
                    if st["slider_span_t"] > head_t:
                        span_dur = st["slider_span_t"] - head_t
                        approx_len = math.hypot(
                            st["slider_last_x"] - st["slider_head_x"],
                            st["slider_last_y"] - st["slider_head_y"],
                        )
                        max_reps = 4 if approx_len < 85.0 else 5
                        max_end_t = min(max_end_t, head_t + max_reps * span_dur + 15.0)
                    too_long = self.ts_ms_grid > max_end_t
                    if too_long.any():
                        ts_slice[too_long] -= 10.0
            elif st["has_prev"]:
                # Prevent active overlap with previous slider and inhuman <60ms bursts
                min_t = max(
                    st["prev_head_t"] + min_hd_dt,
                    st["prev_end_t"] + (min_gap_after_slider if st["prev_was_slider"] else 0.0),
                )
                too_soon = self.ts_ms_grid < min_t
                if too_soon.any():
                    ts_slice[too_soon] -= 10.0

            # 2. POS guardrails
            if not self.has_pos:
                continue
            pos_slice = scores[row_idx, self.pos_start:self.pos_end]
            if st["in_slider"]:
                pos_slice[self.anchor_oob] -= 12.0
                # Also limit individual anchor distance from head so single sliders stay reasonable
                dx = self.pos_x - st["slider_head_x"]
                dy = self.pos_y - st["slider_head_y"]
                d_anchor = torch.hypot(dx, dy)
                far = d_anchor > 440.0
                if far.any():
                    pos_slice[far] -= 10.0
            else:
                pos_slice[self.head_oob] -= 14.0
                if st["has_prev"] and st["cur_t"] >= st["prev_end_t"]:
                    dt = max(15.0, st["cur_t"] - st["prev_end_t"])
                    dx = self.pos_x - st["prev_end_x"]
                    dy = self.pos_y - st["prev_end_y"]
                    dist = torch.hypot(dx, dy)

                    if st["prev_was_slider"]:
                        vel_cap = 1.60 * s
                        max_d = vel_cap * dt
                        if dt <= 105.0:
                            max_d = min(max_d, 150.0 * s)
                        elif dt <= 200.0:
                            max_d = min(max_d, 275.0 * s)
                    else:
                        vel_cap = 1.85 * s
                        max_d = vel_cap * dt
                        if dt <= 105.0:
                            max_d = min(max_d, 165.0 * s)
                        elif dt <= 200.0:
                            max_d = min(max_d, 285.0 * s)

                    excess = torch.clamp((dist - max_d) / 30.0, min=0.0)
                    pen = torch.clamp(2.5 * excess + 1.5 * excess * excess, max=14.0)
                    pos_slice -= pen

                    # Suppress sharp >140 deg back-and-forth snapbacks at fast 1/4 speed
                    if dt <= 105.0 and st["has_prev2"]:
                        vx1 = st["prev_head_x"] - st["prev2_end_x"]
                        vy1 = st["prev_head_y"] - st["prev2_end_y"]
                        n1 = math.hypot(vx1, vy1)
                        if n1 >= 75.0:
                            cos_turn = (vx1 * dx + vy1 * dy) / (n1 * dist.clamp(min=1e-3))
                            sharp = (dist >= 75.0) & (cos_turn < -0.77)
                            if sharp.any():
                                pos_slice[sharp] -= 5.0
        return scores


@dataclass(frozen=True)
class WindowObject:
    kind: str  # "circle" | "slider" | "spinner"
    t0: float
    t1: float
    x0: float
    y0: float
    x1: float
    y1: float
    length: float = 0.0
    slides: int = 1
    max_oob: float = 0.0


def events_to_window_objects(
    events: Sequence[Event],
    data_cfg,
) -> list[WindowObject]:
    """Decode absolute-time MAP Event objects (from Processor._decode / history) into WindowObjects."""
    pos_dec = PositionDecoder(data_cfg)
    cur_t: float | None = None
    cur_pos: tuple[float, float] | None = None
    slider: dict | None = None
    out: list[WindowObject] = []

    def _oob_amount(x: float, y: float) -> float:
        ox = max(0.0, -x, x - _PLAYFIELD_W)
        oy = max(0.0, -y, y - _PLAYFIELD_H)
        return max(ox, oy)

    def _flush_slider(end_t: float | None):
        nonlocal slider
        if slider is None:
            return
        t0 = slider["t0"]
        t1 = end_t if (end_t is not None and end_t > t0) else (slider["last_anchor_t"] or (t0 + 200.0))
        t1 = max(t0 + 20.0, t1)
        anchors = slider["anchors"]
        if anchors:
            pts = [(slider["x"], slider["y"])] + [(a[1], a[2]) for a in anchors]
            curve = _sample_slider_curve(anchors[0][0], pts, num_samples=16)
            arr = np.asarray(curve, dtype=float)
            seg_len = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum()) if len(arr) >= 2 else 0.0
            span_dur = (slider["last_anchor_t"] - t0) if (slider["last_anchor_t"] and slider["last_anchor_t"] > t0) else (t1 - t0)
            slides = max(1, min(16, int(round((t1 - t0) / max(20.0, span_dur)))))
            end_xy = (float(arr[-1, 0]), float(arr[-1, 1])) if (slides % 2 == 1) else (slider["x"], slider["y"])
            max_oob = max((_oob_amount(float(p[0]), float(p[1])) for p in arr), default=0.0)
        else:
            seg_len = 0.0
            slides = 1
            end_xy = (slider["x"], slider["y"])
            max_oob = _oob_amount(slider["x"], slider["y"])
        out.append(WindowObject(
            kind="slider",
            t0=t0,
            t1=t1,
            x0=slider["x"],
            y0=slider["y"],
            x1=end_xy[0],
            y1=end_xy[1],
            length=seg_len,
            slides=slides,
            max_oob=max_oob,
        ))
        slider = None

    for ev in events:
        et = ev.type
        val = ev.value
        if et == E.TIME_SHIFT:
            cur_t = float(val)
        elif et == E.POS:
            x0, y0 = pos_dec.pos(int(val))
            cur_pos = (float(x0), float(y0))
        elif et == E.POS_REFINE and cur_pos is not None:
            rx, ry = pos_dec.refine(cur_pos, int(val))
            cur_pos = (float(rx), float(ry))
        elif et == E.POS_X:
            cur_pos = (float(val), cur_pos[1] if cur_pos else 192.0)
        elif et == E.POS_Y:
            cur_pos = (cur_pos[0] if cur_pos else 256.0, float(val))
        elif et == E.CIRCLE:
            _flush_slider(None)
            if cur_t is not None and cur_pos is not None:
                out.append(WindowObject(
                    kind="circle",
                    t0=cur_t,
                    t1=cur_t,
                    x0=cur_pos[0],
                    y0=cur_pos[1],
                    x1=cur_pos[0],
                    y1=cur_pos[1],
                    max_oob=_oob_amount(cur_pos[0], cur_pos[1]),
                ))
            cur_t = None
            cur_pos = None
        elif et == E.SLIDER_HEAD:
            _flush_slider(None)
            if cur_t is not None and cur_pos is not None:
                slider = {
                    "t0": cur_t,
                    "x": cur_pos[0],
                    "y": cur_pos[1],
                    "anchors": [],
                    "last_anchor_t": None,
                }
            cur_t = None
            cur_pos = None
        elif et in _ANCHOR_CODES:
            if slider is not None and cur_pos is not None:
                slider["anchors"].append((_ANCHOR_CODES[et], cur_pos[0], cur_pos[1]))
                if et == E.RED_ANCHOR:
                    slider["anchors"].append(("B", cur_pos[0], cur_pos[1]))
            cur_pos = None
        elif et == E.LAST_ANCHOR:
            if slider is not None:
                if cur_pos is not None and slider["last_anchor_t"] is None:
                    slider["anchors"].append(("B", cur_pos[0], cur_pos[1]))
                if cur_t is not None:
                    slider["last_anchor_t"] = cur_t
            cur_t = None
            cur_pos = None
        elif et == E.SLIDER_END:
            if slider is not None:
                if not slider["anchors"] and cur_pos is not None:
                    slider["anchors"].append(("L", cur_pos[0], cur_pos[1]))
                _flush_slider(cur_t)
            cur_t = None
            cur_pos = None
        elif et == E.SPINNER:
            _flush_slider(None)
            cur_t = None
            cur_pos = None
    _flush_slider(None)
    out.sort(key=lambda o: o.t0)
    return out


def score_window_objects(
    history_objs: Sequence[WindowObject],
    new_objs: Sequence[WindowObject],
    *,
    target_sr: float | None = 5.5,
    circle_size: float | None = 4.0,
) -> tuple[float, dict[str, float]]:
    """Compute a lower-is-better physics playability penalty for a candidate window.

    Evaluates transitions across the lookback boundary (last history object -> first
    new object) as well as all transitions and sliders inside ``new_objs``.
    """
    s = _sr_scale(target_sr)
    cs = 4.0 if (circle_size is None or not math.isfinite(circle_size)) else float(circle_size)
    radius = max(12.0, 54.4 - 4.48 * cs)

    if not new_objs:
        return 0.0, {"n_new": 0.0, "teleports": 0.0, "spikes": 0.0, "snaps": 0.0, "glitch_sliders": 0.0, "oob": 0.0, "ov1r": 0.0}

    # Include up to the last 2 history objects so boundary transitions & angles are scored
    prefix = list(history_objs[-2:])
    seq = prefix + list(new_objs)
    start_idx = len(prefix)

    pen_teleport = 0.0
    pen_spike = 0.0
    pen_snap = 0.0
    pen_timing = 0.0
    pen_slider = 0.0
    pen_oob = 0.0
    ov1r_count = 0
    trans_count = 0

    for i in range(start_idx, len(seq)):
        cur = seq[i]
        # 1. Off-screen playfield / slider curves
        if cur.max_oob > 2.0:
            pen_oob += 2.0 + 0.25 * cur.max_oob

        # 2. Glitch sliders (buzz repeats, huge length/duration, extreme SV)
        if cur.kind == "slider":
            dur = max(1.0, cur.t1 - cur.t0)
            span_dur = dur / max(1, cur.slides)
            sv = (cur.length / span_dur) * 1000.0
            if cur.slides >= 6 or (cur.slides >= 5 and cur.length < 85.0):
                pen_slider += 6.0 * (cur.slides - 3)
            if dur > 3800.0:
                pen_slider += 3.0 + (dur - 3800.0) / 500.0
            if cur.length > 900.0:
                pen_slider += 3.0 + (cur.length - 900.0) / 200.0
            if sv > 880.0 * s:
                pen_slider += 1.5 * ((sv - 880.0 * s) / 150.0) ** 2

        if i == 0:
            continue
        prev = seq[i - 1]
        trans_count += 1
        dt_hd = cur.t0 - prev.t0
        dt_gap = cur.t0 - prev.t1
        d_tail = math.hypot(cur.x0 - prev.x1, cur.y0 - prev.y1)
        d_eff = min(d_tail, math.hypot(cur.x0 - prev.x0, cur.y0 - prev.y0))
        if d_eff < radius:
            ov1r_count += 1

        # 3. Active object overlap or inhuman tiny dt
        if prev.kind == "slider" and dt_gap < -5.0:
            pen_timing += 10.0
        elif prev.kind == "slider" and dt_gap < 20.0:
            pen_timing += 3.0
        if dt_hd < 58.0 / s:
            pen_timing += 4.0 * ((58.0 / s - dt_hd) / 15.0 + 1.0)

        # 4. Slider-tail teleports & cross-screen jump walls
        eff_dt = max(15.0, dt_gap if prev.kind == "slider" else dt_hd)
        vel = d_tail / eff_dt
        if prev.kind == "slider":
            vel_cap = 1.60 * s
            if vel > vel_cap:
                over = vel - vel_cap
                pen_teleport += 4.0 * over + 6.0 * over * over
            if eff_dt <= 105.0 and d_tail > 150.0 * s:
                over_d = (d_tail - 150.0 * s) / 30.0
                pen_teleport += 3.0 * over_d + 2.0 * over_d * over_d
        else:
            vel_cap = 1.85 * s
            if vel > vel_cap:
                over = vel - vel_cap
                pen_spike += 3.0 * over + 5.0 * over * over
        if eff_dt <= 205.0 and d_tail > 290.0 * s:
            over_d = (d_tail - 290.0 * s) / 30.0
            pen_spike += 3.5 * over_d + 2.0 * over_d * over_d

        # 5. Fast sharp 180-deg snapbacks
        if i >= 2 and eff_dt <= 105.0 and d_tail >= 75.0:
            p2 = seq[i - 2]
            v1x, v1y = prev.x0 - p2.x1, prev.y0 - p2.y1
            v2x, v2y = cur.x0 - prev.x1, cur.y0 - prev.y1
            n1 = math.hypot(v1x, v1y)
            if n1 >= 75.0:
                cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * d_tail)))
                if cos_a < -0.77:  # > 140 deg reversal
                    pen_snap += 2.5 * (-cos_a - 0.77) / 0.23 + 1.0

    ov1r = (ov1r_count / trans_count) if trans_count > 0 else 0.0
    pen_stack = max(0.0, ov1r - 0.28) * 6.0
    total = pen_teleport + pen_spike + pen_snap + pen_timing + pen_slider + pen_oob + pen_stack
    return total, {
        "n_new": float(len(new_objs)),
        "teleports": pen_teleport,
        "spikes": pen_spike,
        "snaps": pen_snap,
        "timing": pen_timing,
        "glitch_sliders": pen_slider,
        "oob": pen_oob,
        "ov1r": ov1r,
    }


def select_best_window_candidate(
    history_objs: Sequence[WindowObject],
    candidates_new_objs: Sequence[Sequence[WindowObject]],
    *,
    target_sr: float | None = 5.5,
    circle_size: float | None = 4.0,
) -> tuple[int, list[float]]:
    """Pick the most playable candidate index among K window continuations.

    Includes an anti-blanking safeguard: if the median candidate produces real hit
    objects (>= 2), candidates that collapse to an empty or near-empty window are
    penalized so the verifier never deletes musical sections just to get 0 physics errors.
    """
    counts = sorted(len(objs) for objs in candidates_new_objs)
    median_n = counts[len(counts) // 2] if counts else 0

    scores: list[float] = []
    for new_objs in candidates_new_objs:
        score, _ = score_window_objects(
            history_objs,
            new_objs,
            target_sr=target_sr,
            circle_size=circle_size,
        )
        # Anti-blanking guard: don't reward dropping a mapped section
        if median_n >= 2 and len(new_objs) < max(1, int(0.35 * median_n)):
            score += 8.0 + 1.5 * (median_n - len(new_objs))
        # Mild tie-breaker toward median object count so all-clean ties stay faithful
        if median_n > 0:
            score += 0.05 * abs(len(new_objs) - median_n)
        scores.append(score)

    best_idx = min(range(len(scores)), key=lambda idx: scores[idx])
    return best_idx, scores
