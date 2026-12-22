"""Exact current-rework osu!lazer Star Rating, PP, and strain metrics via rosu_pp_py."""
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

from typing import Optional


# (CS, AR, OD, HP, SV) used when a beatmap or the user leaves a parameter unset.
DEFAULT_DIFF_PARAMS = (4.0, 9.0, 8.0, 5.0, 1.4)

SPEED_RATIOS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)


@dataclass(frozen=True)
class BeatmapMetrics:
    stars: float
    aim: float
    speed: float
    pp: float
    pp_aim: float
    pp_speed: float
    pp_accuracy: float
    reading: float = 0.0
    pp_reading: float = 0.0
    max_aim_strain: float = 0.0
    max_speed_strain: float = 0.0
    mean_aim_strain: float = 0.0
    mean_speed_strain: float = 0.0
    n_objects: int = 0
    star_ratings: tuple[float, ...] | None = None
    pp_ratings: tuple[float, ...] | None = None


def _finite_nonneg(value, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if (math.isfinite(v) and v >= 0.0) else default


def compute_beatmap_metrics(
    *,
    path: str | Path | None = None,
    content: str | None = None,
    lazer: bool = True,
    compute_speeds: bool = False,
    include_strains: bool = True,
) -> BeatmapMetrics | None:
    """Compute exact rosu_pp_py SR, SS PP, and optional speed curves & strains."""
    if (path is None) == (content is None):
        raise ValueError("Provide exactly one of path or content")
    try:
        import rosu_pp_py as rosu
    except ImportError:
        return None

    try:
        bm = rosu.Beatmap(path=str(path)) if path is not None else rosu.Beatmap(content=content)
        diff = rosu.Difficulty(lazer=lazer)
        da = diff.calculate(bm)
    except Exception:
        return None

    n_objects = int(
        getattr(da, "n_circles", 0)
        + getattr(da, "n_sliders", 0)
        + getattr(da, "n_spinners", 0)
    )
    stars = _finite_nonneg(getattr(da, "stars", 0.0))
    if n_objects < 1 or stars <= 0.0:
        return None

    try:
        pa = rosu.Performance(lazer=lazer).calculate(da)
    except Exception:
        return None

    max_aim_strain = max_speed_strain = mean_aim_strain = mean_speed_strain = 0.0
    if include_strains:
        try:
            st = diff.strains(bm)
            aim_st = [float(x) for x in getattr(st, "aim", []) if math.isfinite(x)]
            spd_st = [float(x) for x in getattr(st, "speed", []) if math.isfinite(x)]
            if aim_st:
                max_aim_strain = max(aim_st)
                mean_aim_strain = sum(aim_st) / len(aim_st)
            if spd_st:
                max_speed_strain = max(spd_st)
                mean_speed_strain = sum(spd_st) / len(spd_st)
        except Exception:
            pass

    pp_val = _finite_nonneg(getattr(pa, "pp", 0.0))
    star_ratings = None
    pp_ratings = None
    if compute_speeds:
        sr_list = []
        pp_list = []
        for ratio in SPEED_RATIOS:
            if abs(ratio - 1.0) < 1e-6:
                sr_list.append(stars)
                pp_list.append(pp_val)
                continue
            try:
                d_r = rosu.Difficulty(lazer=lazer)
                d_r.set_clock_rate(float(ratio))
                da_r = d_r.calculate(bm)
                sr_r = _finite_nonneg(getattr(da_r, "stars", 0.0), stars)
                p_r = rosu.Performance(lazer=lazer)
                p_r.set_clock_rate(float(ratio))
                pa_r = p_r.calculate(da_r)
                pp_r = _finite_nonneg(getattr(pa_r, "pp", 0.0), pp_val)
            except Exception:
                sr_r, pp_r = stars, pp_val
            sr_list.append(sr_r)
            pp_list.append(pp_r)
        star_ratings = tuple(sr_list)
        pp_ratings = tuple(pp_list)

    return BeatmapMetrics(
        stars=stars,
        aim=_finite_nonneg(getattr(da, "aim", 0.0)),
        speed=_finite_nonneg(getattr(da, "speed", 0.0)),
        pp=pp_val,
        pp_aim=_finite_nonneg(getattr(pa, "pp_aim", 0.0)),
        pp_speed=_finite_nonneg(getattr(pa, "pp_speed", 0.0)),
        pp_accuracy=_finite_nonneg(getattr(pa, "pp_accuracy", 0.0)),
        reading=_finite_nonneg(getattr(da, "reading", 0.0)),
        pp_reading=_finite_nonneg(getattr(pa, "pp_reading", 0.0)),
        max_aim_strain=max_aim_strain,
        max_speed_strain=max_speed_strain,
        mean_aim_strain=mean_aim_strain,
        mean_speed_strain=mean_speed_strain,
        n_objects=n_objects,
        star_ratings=star_ratings,
        pp_ratings=pp_ratings,
    )


def _polyline_length(points: Iterable[tuple[float, float]]) -> float:
    pts = list(points)
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        total += math.hypot(x1 - x0, y1 - y0)
    return total


def hits_to_osu_content(
    notes: Iterable,
    *,
    cs: float = 4.0,
    ar: float = 9.0,
    od: float = 8.0,
    hp: float = 5.0,
    sv: float = 1.4,
) -> str:
    """Serialize decoded Hit objects (circles and full slider paths) into a valid osu!standard v14 beatmap."""
    sorted_notes = sorted(notes, key=lambda h: max(0, int(round(h.ms))))
    sv_val = max(0.4, min(3.6, float(sv)))
    beat_len_ms = 600.0  # 100 BPM reference redline
    base_px_per_ms = (sv_val * 100.0) / beat_len_ms

    timing_lines = [f"0,{beat_len_ms:.3f},4,1,0,100,1,0"]
    obj_lines = []
    last_green_ms = -1

    for h in sorted_notes:
        x = max(0, min(512, int(round(h.x))))
        y = max(0, min(384, int(round(h.y))))
        ms = max(0, int(round(h.ms)))
        curve = getattr(h, "curve", None)
        end_ms = getattr(h, "end_ms", None)
        slides = max(1, int(getattr(h, "slides", 1) or 1))
        if getattr(h, "kind", "circle") == "slider_head" and curve and len(curve) >= 2 and end_ms is not None and end_ms > ms:
            px_len = _polyline_length(curve)
            if px_len >= 1.0:
                span_ms = max(20.0, (float(end_ms) - float(ms)) / slides)
                sv_mult = max(0.1, min(10.0, (px_len / span_ms) / max(1e-6, base_px_per_ms)))
                if ms != last_green_ms:
                    timing_lines.append(f"{ms},{-100.0 / sv_mult:.4f},4,1,0,100,0,0")
                    last_green_ms = ms
                ctype = str(getattr(h, "curve_type", "B") or "B")
                if ctype not in ("B", "L", "P", "C"):
                    ctype = "B"
                if ctype == "P" and len(curve) != 3:
                    ctype = "B"
                anchors = "|".join(
                    f"{max(-256, min(768, int(round(px))))}:{max(-256, min(640, int(round(py))))}"
                    for px, py in curve[1:]
                )
                obj_lines.append(f"{x},{y},{ms},2,0,{ctype}|{anchors},{slides},{px_len:.2f}")
                continue
        obj_lines.append(f"{x},{y},{ms},1,0,0:0:0:0:")

    lines = [
        "osu file format v14",
        "",
        "[General]",
        "Mode: 0",
        "",
        "[Difficulty]",
        f"HPDrainRate:{float(hp):.2f}",
        f"CircleSize:{float(cs):.2f}",
        f"OverallDifficulty:{float(od):.2f}",
        f"ApproachRate:{float(ar):.2f}",
        f"SliderMultiplier:{sv_val:.2f}",
        "SliderTickRate:1",
        "",
        "[TimingPoints]",
        *timing_lines,
        "",
        "[HitObjects]",
        *obj_lines,
    ]
    return "\n".join(lines) + "\n"


def compute_window_metrics(
    notes: Iterable,
    *,
    diff_params=None,
    lazer: bool = True,
) -> BeatmapMetrics | None:
    """Compute exact rosu_pp_py SR/PP/strain metrics on a decoded rollout or reference window."""
    note_list = list(notes)
    if len(note_list) < 2:
        return None
    if diff_params is not None:
        vals = diff_params.detach().cpu().reshape(-1).tolist() if hasattr(diff_params, "detach") else list(diff_params)
        cs, ar, od, hp, sv = (float(v) for v in vals[:5])
    else:
        cs, ar, od, hp, sv = DEFAULT_DIFF_PARAMS
    content = hits_to_osu_content(note_list, cs=cs, ar=ar, od=od, hp=hp, sv=sv)
    return compute_beatmap_metrics(content=content, lazer=lazer, compute_speeds=False, include_strains=True)


def sr_pp_reward(
    cand: BeatmapMetrics,
    ref: BeatmapMetrics,
    *,
    target_sr: float | None = None,
) -> dict[str, float]:
    """Bounded (0, 1] SR accuracy, PP/skill balance, and peak-strain spike guard scores."""
    sr_err = cand.stars - ref.stars
    sr_scale = max(0.35, 0.15 * ref.stars)
    sr_score = math.exp(-abs(sr_err) / sr_scale)

    # Extra penalties when drifting sharply above the target ceiling or below the target floor.
    if target_sr is not None and math.isfinite(target_sr) and target_sr > 0.0:
        ceiling = max(float(target_sr), ref.stars) + 0.35
        if cand.stars > ceiling:
            sr_score *= math.exp(-(cand.stars - ceiling) / 0.5)
        floor = min(float(target_sr), ref.stars) - 0.50
        if cand.stars < floor:
            sr_score *= math.exp(-(floor - cand.stars) / 0.6)

    pp_err = cand.pp - ref.pp
    pp_mag = math.exp(-abs(math.log1p(cand.pp) - math.log1p(ref.pp)) / 0.6)

    cand_total_skill = max(1e-4, cand.aim + cand.speed + cand.reading)
    ref_total_skill = max(1e-4, ref.aim + ref.speed + ref.reading)
    skill_l1 = (
        abs(cand.aim / cand_total_skill - ref.aim / ref_total_skill)
        + abs(cand.speed / cand_total_skill - ref.speed / ref_total_skill)
        + abs(cand.reading / cand_total_skill - ref.reading / ref_total_skill)
    ) * 0.5
    balance = math.exp(-skill_l1 / 0.20)

    cand_peak = max(cand.max_aim_strain, cand.max_speed_strain)
    ref_peak = max(ref.max_aim_strain, ref.max_speed_strain, 1.0)
    peak_excess = max(0.0, (cand_peak / ref_peak) - 1.20)
    strain_guard = math.exp(-peak_excess / 0.5)

    pp_score = 0.50 * pp_mag + 0.25 * balance + 0.25 * strain_guard
    return {
        "sr_score": sr_score,
        "pp_score": pp_score,
        "sr_err": sr_err,
        "sr_abs_err": abs(sr_err),
        "pp_err": pp_err,
        "cand_sr": cand.stars,
        "ref_sr": ref.stars,
        "cand_pp": cand.pp,
        "ref_pp": ref.pp,
    }


def osu_content_stack_metrics(content: str) -> dict[str, float]:
    """Compute tail-to-head radius-aware circle overlap rates directly from .osu text."""
    section = None
    cs = 4.0
    objs: list[tuple[float, float, float, float]] = []
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section == "Difficulty" and line.startswith("CircleSize:"):
            try:
                cs = float(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif section == "HitObjects":
            parts = line.split(",")
            if len(parts) < 4:
                continue
            try:
                x, y, typ = float(parts[0]), float(parts[1]), int(parts[3])
            except ValueError:
                continue
            if typ & 8:  # spinner
                continue
            ex, ey = x, y
            if (typ & 2) and len(parts) >= 7:
                try:
                    slides = int(parts[6])
                except ValueError:
                    slides = 1
                if slides % 2 == 1:
                    curve = parts[5].split("|")
                    if len(curve) >= 2 and ":" in curve[-1]:
                        try:
                            sx, sy = curve[-1].split(":")[:2]
                            ex, ey = float(sx), float(sy)
                        except ValueError:
                            pass
            objs.append((x, y, ex, ey))
    n = len(objs)
    if n < 2:
        return {"consec_overlap": 0.0, "overlap_1r": 0.0}
    radius = max(12.0, 54.4 - 4.48 * cs)
    ov_sum = 0.0
    ov_1r = 0
    for i in range(1, n):
        px, py, pex, pey = objs[i - 1]
        x, y, _, _ = objs[i]
        d_eff = min(math.hypot(x - px, y - py), math.hypot(x - pex, y - pey))
        ov_sum += max(0.0, 1.0 - d_eff / (2.0 * radius))
        if d_eff < radius:
            ov_1r += 1
    gaps = n - 1
    return {"consec_overlap": ov_sum / gaps, "overlap_1r": ov_1r / gaps}


def format_beatmap_metrics(metrics: BeatmapMetrics, *, target_sr: float | None = None) -> str:
    """Format a compact single-line summary of rosu_pp_py SR, PP, and peak strains."""
    sr_delta = ""
    if target_sr is not None and math.isfinite(target_sr):
        sr_delta = f" (target {target_sr:.2f}★, delta {metrics.stars - target_sr:+.2f}★)"
    return (
        f"rosu-pp (lazer): {metrics.stars:.2f}★{sr_delta} "
        f"[aim {metrics.aim:.2f} / speed {metrics.speed:.2f} / read {metrics.reading:.2f}] | "
        f"SS {metrics.pp:.1f}pp (aim {metrics.pp_aim:.1f} / spd {metrics.pp_speed:.1f} / acc {metrics.pp_accuracy:.1f} / read {metrics.pp_reading:.1f}) | "
        f"peak strain aim={metrics.max_aim_strain:.1f} spd={metrics.max_speed_strain:.1f}"
    )


def calculate_difficulty(
        content: Optional[str] = None,
        path: Optional[str] = None,
        speed: float = 1.0,
) -> Optional[float]:
    """Calculate the star rating of a beatmap using rosu_pp_py.

    Provide either `content` (the .osu file content as a string) or `path`
    (path to the .osu file). Mirrors the rosu.Beatmap(content=..., path=...) API.

    Args:
        content: The .osu file content as a string.
        path: Path to the .osu file.
        speed: Speed multiplier (clock rate).

    Returns:
        Star rating, or None if calculation fails.
    """
    try:
        import rosu_pp_py as rosu

        if content is not None:
            rosu_map = rosu.Beatmap(content=content)
        elif path is not None:
            rosu_map = rosu.Beatmap(path=str(path))
        else:
            raise ValueError("Either 'content' or 'path' must be provided")

        rosu_diff = rosu.Difficulty()
        if speed != 1.0:
            rosu_diff.set_clock_rate(clock_rate=float(speed))
        attrs = rosu_diff.calculate(rosu_map)
        return round(attrs.stars, 2)
    except Exception as e:
        source = path if path is not None else "<content>"
        print(f"Failed to calculate difficulty for beatmap {source}: {e}")
        return None
