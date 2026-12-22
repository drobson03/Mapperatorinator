import unittest
from types import SimpleNamespace

import torch

from mapperatorinator.event import ContextType, Event, EventRange, EventType as E
from mapperatorinator.inference.playability import (
    PlayabilityGuardrail,
    WindowObject,
    events_to_window_objects,
    score_window_objects,
    select_best_window_candidate,
)


def _dummy_data_cfg():
    return SimpleNamespace(
        position_range=[-256, 768, -256, 640],
        position_precision=32,
        position_refinement=2,
    )


class _DummyTokenizer:
    def __init__(self):
        self.pad_id = 0
        self.sos_id = 1
        self.eos_id = 2
        self.context_sos = {ContextType.TIMING: 3, ContextType.MAP: 5}
        self.context_eos = {ContextType.TIMING: 4, ContextType.MAP: 6}
        self.event_start = {}
        self.event_end = {}
        cur = 10
        data = _dummy_data_cfg()
        x0, x1, y0, y1 = data.position_range
        p = data.position_precision
        n_pos = ((x1 - x0) // p + 1) * ((y1 - y0) // p + 1)
        ref = p // data.position_refinement
        specs = [
            (E.TIME_SHIFT, 700),
            (E.POS, n_pos),
            (E.POS_REFINE, ref * ref),
            (E.CIRCLE, 1),
            (E.SLIDER_HEAD, 1),
            (E.BEZIER_ANCHOR, 1),
            (E.PERFECT_ANCHOR, 1),
            (E.CATMULL_ANCHOR, 1),
            (E.RED_ANCHOR, 1),
            (E.LAST_ANCHOR, 1),
            (E.SLIDER_END, 1),
            (E.SPINNER, 1),
            (E.SPINNER_END, 1),
        ]
        for et, count in specs:
            self.event_start[et] = cur
            self.event_end[et] = cur + count
            cur += count
        self.vocab_size = cur

    def tok(self, et: E, value: int = 0) -> int:
        return self.event_start[et] + value


class PlayabilityVerifierTests(unittest.TestCase):
    def test_slider_tail_teleport_rejected_in_favor_of_playable_candidate(self):
        hist = [
            WindowObject(
                kind="slider", t0=1000.0, t1=1088.0,
                x0=256.0, y0=288.0, x1=246.0, y1=245.0,
                length=44.0, slides=1,
            ),
        ]
        # Candidate 0: 210px teleport off slider tail in 88ms (Caustic Prayer bug)
        cand_bad = [
            WindowObject(kind="circle", t0=1176.0, t1=1176.0, x0=350.0, y0=62.0, x1=350.0, y1=62.0),
            WindowObject(kind="circle", t0=1352.0, t1=1352.0, x0=420.0, y0=200.0, x1=420.0, y1=200.0),
        ]
        # Candidate 1: smooth 85px continuation in 88ms
        cand_good = [
            WindowObject(kind="circle", t0=1176.0, t1=1176.0, x0=280.0, y0=170.0, x1=280.0, y1=170.0),
            WindowObject(kind="circle", t0=1352.0, t1=1352.0, x0=350.0, y0=120.0, x1=350.0, y1=120.0),
        ]
        best_idx, scores = select_best_window_candidate(hist, [cand_bad, cand_good], target_sr=5.5, circle_size=4.0)
        self.assertEqual(best_idx, 1)
        self.assertGreater(scores[0], scores[1] + 5.0)

    def test_anti_blanking_guard_does_not_pick_empty_window_when_others_mapped(self):
        hist = [WindowObject(kind="circle", t0=1000.0, t1=1000.0, x0=200.0, y0=200.0, x1=200.0, y1=200.0)]
        cand_empty = []
        cand_mapped_1 = [
            WindowObject(kind="circle", t0=1180.0, t1=1180.0, x0=280.0, y0=220.0, x1=280.0, y1=220.0),
            WindowObject(kind="circle", t0=1360.0, t1=1360.0, x0=360.0, y0=200.0, x1=360.0, y1=200.0),
            WindowObject(kind="circle", t0=1540.0, t1=1540.0, x0=300.0, y0=140.0, x1=300.0, y1=140.0),
        ]
        cand_mapped_2 = [
            WindowObject(kind="circle", t0=1180.0, t1=1180.0, x0=260.0, y0=210.0, x1=260.0, y1=210.0),
            WindowObject(kind="circle", t0=1360.0, t1=1360.0, x0=330.0, y0=240.0, x1=330.0, y1=240.0),
        ]
        best_idx, scores = select_best_window_candidate(
            hist, [cand_empty, cand_mapped_1, cand_mapped_2], target_sr=5.5, circle_size=4.0
        )
        self.assertIn(best_idx, (1, 2))
        self.assertGreater(scores[0], 8.0)

    def test_glitch_buzz_slider_and_oob_curve_penalized(self):
        buzz = WindowObject(
            kind="slider", t0=2000.0, t1=2636.0,
            x0=200.0, y0=72.0, x1=194.0, y1=29.0,
            length=44.0, slides=7, max_oob=0.0,
        )
        oob = WindowObject(
            kind="slider", t0=2000.0, t1=2200.0,
            x0=200.0, y0=10.0, x1=220.0, y1=20.0,
            length=80.0, slides=1, max_oob=25.0,
        )
        clean = WindowObject(
            kind="slider", t0=2000.0, t1=2200.0,
            x0=200.0, y0=100.0, x1=280.0, y1=100.0,
            length=80.0, slides=1, max_oob=0.0,
        )
        s_buzz, d_buzz = score_window_objects([], [buzz], target_sr=5.5)
        s_oob, d_oob = score_window_objects([], [oob], target_sr=5.5)
        s_clean, _ = score_window_objects([], [clean], target_sr=5.5)
        self.assertGreater(d_buzz["glitch_sliders"], 10.0)
        self.assertGreater(d_oob["oob"], 5.0)
        self.assertEqual(s_clean, 0.0)
        self.assertGreater(s_buzz, s_clean)
        self.assertGreater(s_oob, s_clean)

    def test_events_to_window_objects_tracks_slider_tail_and_repeats(self):
        cfg = _dummy_data_cfg()
        events = [
            Event(E.TIME_SHIFT, 1000),
            Event(E.POS_X, 100),
            Event(E.POS_Y, 100),
            Event(E.SLIDER_HEAD, 0),
            Event(E.TIME_SHIFT, 1200),
            Event(E.POS_X, 200),
            Event(E.POS_Y, 100),
            Event(E.LAST_ANCHOR, 0),
            Event(E.TIME_SHIFT, 1400),
            Event(E.SLIDER_END, 0),
        ]
        objs = events_to_window_objects(events, cfg)
        self.assertEqual(len(objs), 1)
        # 2 slides returns to head (100, 100)
        self.assertEqual(objs[0].slides, 2)
        self.assertAlmostEqual(objs[0].x1, 100.0, places=1)
        self.assertAlmostEqual(objs[0].length, 100.0, places=1)


class PlayabilityGuardrailTests(unittest.TestCase):
    def test_guardrail_suppresses_slider_tail_teleport_without_nan(self):
        tok = _DummyTokenizer()
        cfg = _dummy_data_cfg()
        guard = PlayabilityGuardrail(tok, cfg, torch.device("cpu"), target_sr=5.5, circle_size=4.0)

        # Find POS index near (256, 256) and near (448, 32) (far teleport > 290px away)
        def pos_val(x, y):
            x0, x1, y0, _ = cfg.position_range
            p = cfg.position_precision
            w = (x1 - x0) // p + 1
            return (x - x0) // p + ((y - y0) // p) * w

        p_head = pos_val(256, 288)
        p_tail = pos_val(256, 256)
        p_near = pos_val(288, 192)   # ~71px from tail
        p_far = pos_val(448, 32)     # ~295px from tail

        # Prompt ends with a slider at t=1000..1090 ending at (256, 256), then TIME_SHIFT t=1180 (dt=90ms)
        prompt = torch.tensor([[
            tok.context_sos[ContextType.MAP],
            tok.tok(E.TIME_SHIFT, 100),
            tok.tok(E.POS, p_head),
            tok.tok(E.SLIDER_HEAD),
            tok.tok(E.TIME_SHIFT, 109),
            tok.tok(E.POS, p_tail),
            tok.tok(E.LAST_ANCHOR),
            tok.tok(E.TIME_SHIFT, 109),
            tok.tok(E.SLIDER_END),
            tok.tok(E.TIME_SHIFT, 118),
        ]], dtype=torch.long)

        guard.init_from_prompt(prompt)
        scores = torch.zeros((1, tok.vocab_size), dtype=torch.float32)
        guard.apply(scores)

        self.assertTrue(torch.isfinite(scores).all())
        near_score = scores[0, tok.tok(E.POS, p_near)].item()
        far_score = scores[0, tok.tok(E.POS, p_far)].item()
        oob_score = scores[0, tok.tok(E.POS, pos_val(-128, -128))].item()
        self.assertAlmostEqual(near_score, 0.0, places=5)
        self.assertLess(far_score, -10.0)
        self.assertLess(oob_score, -10.0)

    def test_guardrail_batched_rows_independent_and_resets_cleanly(self):
        tok = _DummyTokenizer()
        cfg = _dummy_data_cfg()
        guard = PlayabilityGuardrail(tok, cfg, torch.device("cpu"), target_sr=5.5, circle_size=4.0)
        prompt = torch.tensor([
            [tok.context_sos[ContextType.MAP], tok.tok(E.TIME_SHIFT, 50)],
            [tok.context_sos[ContextType.MAP], tok.tok(E.TIME_SHIFT, 50)],
        ], dtype=torch.long)
        guard.init_from_prompt(prompt)
        # Row 0 enters a slider; row 1 emits a circle
        p_center = (256 - (-256)) // 32 + ((192 - (-256)) // 32) * ((768 - (-256)) // 32 + 1)
        guard.update(torch.tensor([[tok.tok(E.POS, p_center)], [tok.tok(E.POS, p_center)]]))
        guard.update(torch.tensor([[tok.tok(E.SLIDER_HEAD)], [tok.tok(E.CIRCLE)]]))
        self.assertTrue(guard._rows[0]["in_slider"])
        self.assertFalse(guard._rows[1]["in_slider"])


if __name__ == "__main__":
    unittest.main()
