"""Write osu! break periods into a generated .osu file.

The generator leaves real rests in the music empty but never writes ``[Events]`` break
periods, so the game treats them as gameplay (no break overlay, HP keeps draining).
Placement follows osu!lazer's editor auto-break rules: a break starts 200 ms after the
previous object ends and ends once the next object needs to be visible (its approach
preempt, at least 650 ms), and must last at least 650 ms. Only gaps of at least
``min_gap_ms`` between objects get a break, so short rests inside a section stay playable.
"""
from __future__ import annotations

import re

GAP_BEFORE_BREAK_MS = 200.0
MIN_GAP_AFTER_BREAK_MS = 650.0
MIN_BREAK_DURATION_MS = 650.0
DEFAULT_MIN_GAP_MS = 5000.0

_SECTION_RE = re.compile(r"^\[(?P<name>[^\]]+)\]\s*$")


def _sections(lines: list[str]) -> dict[str, tuple[int, int]]:
    """Map section name -> (first content line index, end index exclusive)."""
    heads = [(i, m.group("name")) for i, line in enumerate(lines) if (m := _SECTION_RE.match(line.strip()))]
    out = {}
    for k, (i, name) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        out[name] = (i + 1, end)
    return out


def _key_values(lines: list[str], span: tuple[int, int] | None) -> dict[str, str]:
    if span is None:
        return {}
    out = {}
    for line in lines[span[0]:span[1]]:
        key, sep, value = line.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def approach_preempt_ms(approach_rate: float) -> float:
    if approach_rate < 5:
        return 1200.0 + 600.0 * (5 - approach_rate) / 5
    return 1200.0 - 750.0 * (approach_rate - 5) / 5


def object_spans(osu_text: str) -> list[tuple[float, float]]:
    """(start_ms, end_ms) of every hit object, with slider/spinner/hold end times resolved."""
    lines = osu_text.replace("\r\n", "\n").split("\n")
    sections = _sections(lines)
    difficulty = _key_values(lines, sections.get("Difficulty"))
    slider_multiplier = float(difficulty.get("SliderMultiplier", 1.4)) or 1.4

    reds, greens = [], []
    if "TimingPoints" in sections:
        a, b = sections["TimingPoints"]
        for line in lines[a:b]:
            parts = line.strip().split(",")
            if len(parts) < 2 or not parts[0]:
                continue
            try:
                time, beat_length = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            uninherited = len(parts) < 7 or parts[6].strip() == "1"
            (reds if uninherited else greens).append((time, beat_length))
    reds.sort()
    greens.sort()

    def red_at(t):
        current = reds[0][1] if reds else 500.0
        current_time = reds[0][0] if reds else float("-inf")
        for time, beat_length in reds:
            if time > t:
                break
            current, current_time = beat_length, time
        return current_time, current

    def sv_at(t, red_time):
        sv = 1.0
        for time, beat_length in greens:
            if time > t:
                break
            if time >= red_time and beat_length < 0:
                sv = min(10.0, max(0.1, -100.0 / beat_length))
        return sv

    spans = []
    if "HitObjects" not in sections:
        return spans
    a, b = sections["HitObjects"]
    for line in lines[a:b]:
        parts = line.strip().split(",")
        if len(parts) < 4:
            continue
        try:
            start, kind = float(parts[2]), int(parts[3])
        except ValueError:
            continue
        end = start
        try:
            if kind & 2 and len(parts) >= 8:  # slider
                slides, length = int(parts[6]), float(parts[7])
                red_time, beat_length = red_at(start)
                sv = sv_at(start, red_time)
                end = start + slides * length / (slider_multiplier * 100.0 * sv) * beat_length
            elif kind & 8 and len(parts) >= 6:  # spinner
                end = float(parts[5])
            elif kind & 128 and len(parts) >= 6:  # mania hold
                end = float(parts[5].split(":")[0])
        except ValueError:
            pass
        spans.append((start, max(start, end)))
    spans.sort()
    return spans


def compute_break_periods(osu_text: str, min_gap_ms: float = DEFAULT_MIN_GAP_MS) -> list[tuple[int, int]]:
    lines = osu_text.replace("\r\n", "\n").split("\n")
    difficulty = _key_values(lines, _sections(lines).get("Difficulty"))
    approach_rate = float(difficulty.get("ApproachRate", difficulty.get("OverallDifficulty", 5)))
    lead_in = max(MIN_GAP_AFTER_BREAK_MS, approach_preempt_ms(approach_rate))

    breaks = []
    prev_end = None
    for start, end in object_spans(osu_text):
        if prev_end is not None and start - prev_end >= min_gap_ms:
            break_start = prev_end + GAP_BEFORE_BREAK_MS
            break_end = start - lead_in
            if break_end - break_start >= MIN_BREAK_DURATION_MS:
                breaks.append((int(round(break_start)), int(round(break_end))))
        prev_end = end if prev_end is None else max(prev_end, end)
    return breaks


def add_break_periods(osu_text: str, min_gap_ms: float = DEFAULT_MIN_GAP_MS) -> str:
    """Replace the ``[Events]`` break periods with ones computed from the hit objects."""
    newline = "\r\n" if "\r\n" in osu_text else "\n"
    lines = osu_text.replace("\r\n", "\n").split("\n")
    sections = _sections(lines)
    if "Events" not in sections:
        return osu_text
    breaks = compute_break_periods(osu_text, min_gap_ms)

    a, b = sections["Events"]
    events = [line for line in lines[a:b] if not re.match(r"^\s*(2|Break)\s*,", line)]
    break_lines = [f"2,{start},{end}" for start, end in breaks]
    header = next((i for i, line in enumerate(events) if line.strip() == "//Break Periods"), None)
    if header is not None:
        events[header + 1:header + 1] = break_lines
    else:
        events[0:0] = ["//Break Periods", *break_lines]
    lines[a:b] = events
    return newline.join(lines)
