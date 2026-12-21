import unittest

from mapperatorinator.beatmap.breaks import add_break_periods, compute_break_periods, object_spans

OSU = """osu file format v14

[Difficulty]
HPDrainRate:5
CircleSize:4
OverallDifficulty:8
ApproachRate:9
SliderMultiplier:1.4
SliderTickRate:1

[Events]
//Background and Video events
//Break Periods
2,100,200
//Storyboard Layer 0 (Background)

[TimingPoints]
0,500,4,2,0,100,1,0
20000,-50,4,2,0,100,0,0

[HitObjects]
256,192,1000,1,0,0:0:0:0:
256,192,2000,2,0,L|356:192,1,140,0|0,0:0|0:0,0:0:0:0:
256,192,12000,1,0,0:0:0:0:
256,192,13000,12,0,16000,0:0:0:0:
256,192,18000,1,0,0:0:0:0:
256,192,20000,2,0,L|356:192,2,280,0|0|0,0:0|0:0|0:0,0:0:0:0:
256,192,30000,1,0,0:0:0:0:
"""


class BreakPeriodsTest(unittest.TestCase):
    def test_object_end_times(self):
        spans = object_spans(OSU)
        self.assertEqual(spans[1], (2000.0, 2500.0))      # 140px at 1.4x, 500ms beat -> one beat
        self.assertEqual(spans[3], (13000.0, 16000.0))    # spinner end
        self.assertEqual(spans[5], (20000.0, 21000.0))    # 2 slides of 280px at SV 2x -> half a beat each

    def test_breaks_respect_object_ends_and_min_gap(self):
        breaks = compute_break_periods(OSU, min_gap_ms=5000)
        # 2500 -> 12000 gets a break; 16000 -> 18000 is too short; 21000 -> 30000 gets one.
        self.assertEqual(breaks, [(2700, 11350), (21200, 29350)])

    def test_add_break_periods_replaces_existing(self):
        out = add_break_periods(OSU)
        events = out.split("[Events]")[1].split("[TimingPoints]")[0]
        self.assertNotIn("2,100,200", events)
        self.assertIn("//Break Periods\n2,2700,11350\n2,21200,29350\n//Storyboard", events)
        self.assertIn("[HitObjects]", out)


if __name__ == "__main__":
    unittest.main()
