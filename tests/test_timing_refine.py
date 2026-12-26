from datetime import timedelta
import math
import unittest

import numpy as np
import torch
from slider import TimingPoint

from mappu.event import ContextType, EventType as E
from mappu.inference.playability import PlayabilityGuardrail
from mappu.inference.timing_refine import refine_timing_with_audio
from test_playability_guided_decode import _DummyTokenizer, _dummy_data_cfg


def _synth_click_track(segments, sr=16000):
    """Synthesize realistic drum-like hits (with 5ms attack + quiet bed) at exact beat positions."""
    total_ms = max(end_ms for _, end_ms, _, _ in segments)
    n = int(total_ms * sr / 1000.0) + sr
    rng = np.random.default_rng(0)
    # Realistic mastered drum hit (22 ms rise to peak flux after perceptual onset)
    wav = (0.04 * rng.standard_normal(n)).astype(np.float32)
    click_len = int(0.060 * sr)
    t_c = np.arange(click_len, dtype=np.float32) / sr
    env = np.where(t_c < 0.022, (t_c / 0.022) ** 2, np.exp(-(t_c - 0.022) / 0.015))
    click = env * (0.65 * np.sin(2 * math.pi * 110.0 * t_c) + 0.35 * np.sin(2 * math.pi * 2800.0 * t_c))

    for start_ms, end_ms, bpm, off_ms in segments:
        mpb = 60000.0 / bpm
        k = int(math.ceil((start_ms - off_ms) / mpb))
        while True:
            t_ms = off_ms + k * mpb
            if t_ms >= end_ms:
                break
            idx = int(round(t_ms * sr / 1000.0))
            if 0 <= idx and idx + click_len < n:
                wav[idx:idx + click_len] += click
            k += 1
    peak = np.max(np.abs(wav))
    return wav / peak if peak > 0 else wav


def _tp(offset_ms: float, bpm: float) -> TimingPoint:
    return TimingPoint(timedelta(milliseconds=offset_ms), 60000.0 / bpm, 4, 2, -1, 100, None, False)


class TimingRefineTests(unittest.TestCase):
    def test_jittery_constant_bpm_collapses_to_single_exact_redline(self):
        sr = 16000
        true_bpm = 184.0
        true_off = 120.0
        audio = _synth_click_track([(0.0, 45000.0, true_bpm, true_off)], sr=sr)
        # Simulate noisy super_timing jitter (bouncing 182 / 184 / 188 + shifted offsets)
        noisy = [
            _tp(112.0, 184.0),
            _tp(10000.0, 182.0),
            _tp(12500.0, 188.0),
            _tp(20000.0, 184.0),
            _tp(31000.0, 182.0),
            _tp(33000.0, 185.0),
        ]
        refined = refine_timing_with_audio(noisy, audio, sample_rate=sr)
        reds = [tp for tp in refined if tp.parent is None]
        self.assertEqual(len(reds), 1)
        got_bpm = 60000.0 / reds[0].ms_per_beat
        got_off = reds[0].offset.total_seconds() * 1000.0
        self.assertAlmostEqual(got_bpm, true_bpm, delta=0.1)

        # Shifting the audio by +40ms must shift the phase-locked redline by +40ms (±2.5ms)
        audio_shifted = _synth_click_track([(0.0, 45000.0, true_bpm, true_off + 40.0)], sr=sr)
        noisy_shifted = [_tp(tp.offset.total_seconds() * 1000.0 + 40.0, 60000.0 / tp.ms_per_beat) for tp in noisy]
        reds_s = [tp for tp in refine_timing_with_audio(noisy_shifted, audio_shifted, sample_rate=sr) if tp.parent is None]
        self.assertEqual(len(reds_s), 1)
        got_off_s = reds_s[0].offset.total_seconds() * 1000.0
        mpb = 60000.0 / true_bpm
        delta_err = abs((((got_off_s - got_off) - 40.0 + mpb / 2) % mpb) - mpb / 2)
        self.assertLess(delta_err, 2.5)

    def test_genuine_tempo_change_is_preserved_and_blips_dropped(self):
        sr = 16000
        audio = _synth_click_track([
            (0.0, 30000.0, 165.0, 150.0),
            (30000.0, 60000.0, 115.0, 30100.0),
        ], sr=sr)
        noisy = [
            _tp(142.0, 165.0),
            _tp(15000.0, 163.0),
            _tp(16200.0, 165.0),
            _tp(29100.0, 140.0),  # tiny 1s transition blip
            _tp(30090.0, 115.0),
            _tp(45000.0, 114.5),
        ]
        refined = refine_timing_with_audio(noisy, audio, sample_rate=sr)
        reds = [tp for tp in refined if tp.parent is None]
        self.assertEqual(len(reds), 2)
        self.assertAlmostEqual(60000.0 / reds[0].ms_per_beat, 165.0, delta=0.2)
        self.assertAlmostEqual(60000.0 / reds[1].ms_per_beat, 115.0, delta=0.2)

    def test_beat_snap_logit_bias_boosts_on_grid_and_penalizes_off_grid(self):
        tok = _DummyTokenizer()
        cfg = _dummy_data_cfg()
        guard = PlayabilityGuardrail(tok, cfg, torch.device("cpu"), target_sr=5.5, circle_size=4.0)
        # 150 BPM -> 400ms per beat -> 1/4 ticks at 0, 100, 200, 300, 400ms
        # With +5ms half-step de-bias, TIME_SHIFT step 10 -> 105ms (5ms off 100ms tick -> boosted)
        # TIME_SHIFT step 15 -> 155ms (45ms off 1/4, 22ms off 1/6 -> penalized)
        guard.set_window_timing(0.0, [_tp(0.0, 150.0)])
        prompt = torch.tensor([[tok.context_sos[ContextType.MAP]]], dtype=torch.long)
        guard.init_from_prompt(prompt)
        scores = torch.zeros((1, tok.vocab_size), dtype=torch.float32)
        guard.apply(scores)
        self.assertTrue(torch.isfinite(scores).all())
        on_grid = scores[0, tok.tok(E.TIME_SHIFT, 10)].item()
        off_grid = scores[0, tok.tok(E.TIME_SHIFT, 15)].item()
        self.assertGreater(on_grid, 0.5)
        self.assertLess(off_grid, -0.5)

    def test_detect_audio_redlines_steady_and_manual_bpm(self):
        from mappu.inference.timing_refine import detect_audio_redlines

        sr = 16000
        audio = _synth_click_track([(0.0, 26000.0, 174.0, 220.0)], sr=sr)
        reds = detect_audio_redlines(audio, sample_rate=sr)
        self.assertEqual(len(reds), 1)
        off, mpb, meter = reds[0]
        self.assertEqual(meter, 4)
        self.assertAlmostEqual(60000.0 / mpb, 174.0, delta=0.25)
        # Offset is phase-locked (allowing ~13ms STFT Hann pre-ring on synthetic step clicks)
        phase_err = abs(((off - 220.0) + mpb / 2.0) % mpb - mpb / 2.0)
        self.assertLess(phase_err, 18.0, f"Auto-detected offset {off} out of phase with 220 ms")

        # Shifting audio by +40ms must shift the auto-detected phase by +40ms (±2.5ms)
        audio_s = _synth_click_track([(0.0, 26000.0, 174.0, 260.0)], sr=sr)
        reds_s = detect_audio_redlines(audio_s, sample_rate=sr)
        self.assertEqual(len(reds_s), 1)
        off_s, mpb_s, _ = reds_s[0]
        self.assertAlmostEqual(60000.0 / mpb_s, 174.0, delta=0.25)
        delta_err = abs((((off_s - off) - 40.0 + mpb / 2.0) % mpb) - mpb / 2.0)
        self.assertLess(delta_err, 2.5, f"Shift tracking error {delta_err:.2f}ms")

        # Manual BPM with omitted offset auto-locks exact phase matching auto mode
        reds_man = detect_audio_redlines(audio, sample_rate=sr, bpm=174.0)
        self.assertEqual(len(reds_man), 1)
        off_m, mpb_m, _ = reds_man[0]
        self.assertAlmostEqual(60000.0 / mpb_m, 174.0, delta=1e-6)
        phase_err_m = abs(((off_m - off) + mpb_m / 2.0) % mpb_m - mpb_m / 2.0)
        self.assertLess(phase_err_m, 2.5)


if __name__ == "__main__":
    unittest.main()
