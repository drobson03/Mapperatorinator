import unittest
from datetime import timedelta

from slider import TimingPoint

from mapperatorinator.inference.timing_merge import merge_redundant_redlines


def red(ms, bpm, meter=4):
    return TimingPoint(timedelta(milliseconds=ms), 60000.0 / bpm, meter, 2, -1, 100, None, False)


def beats(start, end, bpm):
    mpb = 60000.0 / bpm
    out, t = [], start
    while t < end:
        out.append(round(t))
        t += mpb
    return out


class MergeRedundantRedlinesTest(unittest.TestCase):
    def test_octave_flips_and_meter_noise_collapse(self):
        # One 110 BPM grid that the generator wrote as 110/220 flips with noisy meters.
        timing = [red(500, 110), red(500 + 4 * 545.4545, 220, 5), red(500 + 8 * 545.4545, 110, 7),
                  red(500 + 12 * 545.4545, 110, 6)]
        markers = beats(500, 20000, 220)
        merged = merge_redundant_redlines(timing, markers, end_ms=20000)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(60000.0 / merged[0].ms_per_beat, 110.0, delta=0.1)
        self.assertEqual(merged[0].meter, 4)

    def test_rounding_reanchors_collapse_to_decimal_bpm(self):
        markers = beats(300, 60000, 128.07)
        timing = [red(300, 128.0), red(markers[40], 128.5), red(markers[80], 128.0)]
        merged = merge_redundant_redlines(timing, markers, end_ms=60000)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(60000.0 / merged[0].ms_per_beat, 128.07, delta=0.02)

    def test_real_tempo_change_is_kept(self):
        markers = beats(0, 20000, 150) + beats(20000, 40000, 165)
        timing = [red(0, 150), red(20000, 165)]
        merged = merge_redundant_redlines(timing, markers, end_ms=40000)
        self.assertEqual(len(merged), 2)

    def test_phase_shift_with_same_bpm_is_kept(self):
        # Same BPM but the beat moves by half a beat (e.g. a skipped half bar): keep both lines.
        markers = beats(0, 10000, 120) + beats(10250, 20000, 120)
        timing = [red(0, 120), red(10250, 120)]
        merged = merge_redundant_redlines(timing, markers, end_ms=20000)
        self.assertEqual(len(merged), 2)


if __name__ == "__main__":
    unittest.main()
