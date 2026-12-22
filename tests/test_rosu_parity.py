"""Compares the Blood port of rosu-pp with the Rust original on random beatmaps.

The Rust numbers are recorded in rosu_expected.json. To record them again, for example after
changing random_map, put rosu_pp_py from the lazer-20260706 branch of
https://github.com/drobson03/rosu-pp-py on PYTHONPATH and run this file with --record.
"""
import json
import math
import random
import sys
import unittest
from dataclasses import astuple
from pathlib import Path

from mapperatorinator.beatmap.rosu_blood import Rating, RosuError, rate_beatmap

EXPECTED = Path(__file__).with_name("rosu_expected.json")
SEEDS = 100
CORRUPTIONS = [b"999999999999", b"-", b"1e30", b"nan", b"inf", b"\xc2\xa0", b"\xe3\x80\x80", b"\xff", b"\n", b",,", b"|"]


def random_slider(r: random.Random, x: int, y: int) -> str:
    kind = r.choice("BBLPC")
    count = {"P": 2, "L": r.choice([1, 3])}.get(kind, r.randint(1, 7))
    points = []
    px, py = x, y
    for _ in range(count):
        # Repeating a point is how the format marks a corner.
        if not points or r.random() > 0.15:
            px += r.randint(-150, 150)
            py += r.randint(-150, 150)
        points.append(f"{px}:{py}")
    length = r.choice([r.uniform(20, 400), r.uniform(1, 30)])
    return f"0,{kind}|{'|'.join(points)},{r.choice([1, 1, 2, 3, r.randint(1, 15)])},{length:.4f}"


def random_map(r: random.Random) -> bytes:
    beat = 60000 / r.uniform(60, 300)
    ms = r.uniform(-500, 3000)
    timing = [f"{ms:.0f},{beat:.6f},4,2,1,60,1,0"]
    objects = []
    spread = r.choice([0, 2, 40, 512])  # stacks, near-stacks, streams, jumps
    slider_odds = r.choice([0.05, 0.4, 0.85])
    x, y = 256, 192
    for _ in range(r.choice([20, 60, 200])):
        ms += beat * r.choice([0.125, 0.25, 0.25, 0.5, 0.5, 1, 2])
        x = max(0, min(512, x + r.randint(-spread, spread)))
        y = max(0, min(384, y + r.randint(-spread, spread)))
        if r.random() < 0.15:
            velocity = r.choice([-100, -50, -200, -25, -1000, -10, "nan", 0])
            timing.append(f"{ms:.0f},{velocity},4,2,1,60,0,{r.choice([0, 1, 8])}")
        roll = r.random()
        if roll < slider_odds:
            objects.append(f"{x},{y},{ms:.0f},{r.choice([2, 6])},{random_slider(r, x, y)}")
        elif roll < slider_odds + 0.02:
            objects.append(f"256,192,{ms:.0f},12,0,{ms + r.choice([0, 500, 3000]):.0f}")
        else:
            objects.append(f"{x},{y},{ms:.0f},{r.choice([1, 5])},0,0:0:0:0:")
    text = "\n".join([
        f"osu file format v{r.choice([14, 14, 128, 3, 5, 7, 9, 12])}",
        "[General]", f"StackLeniency: {r.choice([0, 0.2, 0.7, 1])}", "Mode: 0",
        "[Difficulty]", f"CircleSize:{r.uniform(0, 10):.1f}", f"OverallDifficulty:{r.uniform(0, 10):.1f}",
        *([f"ApproachRate:{r.uniform(0, 10):.1f}"] if r.random() < 0.9 else []),
        f"SliderMultiplier:{r.uniform(0.4, 3.6):.2f}", f"SliderTickRate:{r.choice([0.5, 1, 2, 4])}",
        "[TimingPoints]", *timing, "[HitObjects]", *objects,
    ])
    if r.random() < 0.1:
        return b"\xff\xfe" + text.encode("utf-16-le")
    data = bytearray(text.encode())
    if r.random() < 0.4:
        start = data.index(b"[Difficulty]")
        for _ in range(r.choice([1, 5, 30])):
            at = r.randrange(start, len(data))
            data[at:at + r.choice([0, 1, 10])] = r.choice(CORRUPTIONS)
    return bytes(data)


def random_case(seed: int) -> tuple[bytes, dict]:
    r = random.Random(seed)
    osu = random_map(r)
    lazer, hidden = r.random() < 0.6, r.random() < 0.4
    return osu, dict(lazer=lazer, hidden=hidden, clock_rates=(1.0, r.choice([0.5, 0.75, 1.25, 1.5, 2.0])))


def rust_rating(osu: bytes, clock_rate: float, lazer: bool, hidden: bool) -> Rating:
    import rosu_pp_py

    options = dict(lazer=lazer, mods="HD" if hidden else "", clock_rate=clock_rate)
    beatmap = rosu_pp_py.Beatmap(bytes=osu)
    difficulty = rosu_pp_py.Difficulty(**options)
    d = difficulty.calculate(beatmap)
    strains = difficulty.strains(beatmap)
    p = rosu_pp_py.Performance(**options).calculate(d)
    aim = [s for s in strains.aim if math.isfinite(s)] or [0.0]
    speed = [s for s in strains.speed if math.isfinite(s)] or [0.0]
    return Rating(
        stars=d.stars, aim=d.aim, speed=d.speed, reading=d.reading,
        n_circles=d.n_circles, n_sliders=d.n_sliders, n_spinners=d.n_spinners, max_combo=d.max_combo,
        pp=p.pp, pp_aim=p.pp_aim, pp_speed=p.pp_speed, pp_accuracy=p.pp_accuracy, pp_reading=p.pp_reading,
        max_aim_strain=max(aim), mean_aim_strain=sum(aim) / len(aim),
        max_speed_strain=max(speed), mean_speed_strain=sum(speed) / len(speed),
        speed_note_count=d.speed_note_count,
        reading_difficult_note_count=d.reading_difficult_note_count,
        aim_difficult_slider_count=d.aim_difficult_slider_count,
    )


class TestRosuParity(unittest.TestCase):
    def test_matches_rust_on_random_maps(self):
        expected = json.loads(EXPECTED.read_text())
        self.assertEqual(len(expected), SEEDS)
        for seed, want_by_rate in enumerate(expected):
            osu, options = random_case(seed)
            for want, got in zip(want_by_rate, rate_beatmap(osu, **options), strict=True):
                for name, a, b in zip(Rating.__dataclass_fields__, want, astuple(got), strict=True):
                    if math.isnan(a) and math.isnan(b):
                        continue
                    with self.subTest(seed=seed, field=name, **options):
                        self.assertTrue(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"rust {a}, blood {b}")

    def test_refuses_other_modes(self):
        with self.assertRaises(RosuError):
            rate_beatmap("osu file format v14\n[General]\nMode: 3\n[HitObjects]\n64,192,1000,1,0\n")


def record() -> None:
    rows = []
    for seed in range(SEEDS):
        osu, options = random_case(seed)
        rates = options.pop("clock_rates")
        rows.append(json.dumps([astuple(rust_rating(osu, rate, **options)) for rate in rates]))
    EXPECTED.write_text("[\n" + ",\n".join(rows) + "\n]\n")


if __name__ == "__main__":
    if "--record" in sys.argv:
        record()
    else:
        unittest.main()
