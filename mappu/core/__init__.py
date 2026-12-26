"""ctypes binding for Mappu's unified Blood core (`libmappu_core.so`), with cross-platform `rosu-pp-py` fallback.

Provides osu!standard star rating & PP (`mappu_rate_beatmap`) plus shared polar-flow physics masks,
cursor state encoding, slider geometry, and Best-of-K candidate scoring (`core/`).
- On Linux x86_64 (or whenever `MAPPU_CORE_LIB` is set), uses the compiled Blood library.
- On Windows, macOS, or Linux ARM64 where the Linux `.so` cannot load, automatically falls
  back to `rosu-pp-py` (`drobson03/rosu-pp-py@lazer-20260706`) and pure-Python physics.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import platform
from typing import Sequence

_OK, _UNSUPPORTED_MODE = 1, 2


class RosuError(RuntimeError):
    """The beatmap could not be rated."""


@dataclass(frozen=True)
class Rating:
    """Ratings of one beatmap at one clock rate. The order matches `write_fields` in lib.blood."""
    stars: float
    aim: float
    speed: float
    reading: float
    n_circles: float
    n_sliders: float
    n_spinners: float
    max_combo: float
    pp: float
    pp_aim: float
    pp_speed: float
    pp_accuracy: float
    pp_reading: float
    max_aim_strain: float
    mean_aim_strain: float
    max_speed_strain: float
    mean_speed_strain: float
    speed_note_count: float
    reading_difficult_note_count: float
    aim_difficult_slider_count: float

    @property
    def n_objects(self) -> int:
        return int(self.n_circles + self.n_sliders + self.n_spinners)


_N_FIELDS = len(Rating.__dataclass_fields__)


_BUNDLED_LIB = Path(__file__).with_name("libmappu_core.so")


def _is_linux_x86_64() -> bool:
    return platform.system().lower() == "linux" and platform.machine().lower() in ("x86_64", "amd64")


def resolve_library_path() -> str:
    """Return MAPPU_CORE_LIB (or legacy ROSU_BLOOD_LIB) if set, otherwise bundled libmappu_core.so."""
    env_path = os.environ.get("MAPPU_CORE_LIB", "").strip() or os.environ.get("ROSU_BLOOD_LIB", "").strip()
    if env_path:
        return env_path
    if _is_linux_x86_64() and _BUNDLED_LIB.is_file():
        return str(_BUNDLED_LIB)
    raise ImportError(
        "MAPPU_CORE_LIB is not set and bundled Linux x86_64 libmappu_core.so is unavailable on this platform; "
        "install `git+https://github.com/drobson03/rosu-pp-py.git@lazer-20260706` for cross-platform rating "
        "or build core/"
    )


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    path = resolve_library_path()
    try:
        lib = ctypes.CDLL(path)
    except OSError as e:
        raise ImportError(f"Cannot load the mappu_core library ({path}): {e}") from e
    doubles = ctypes.POINTER(ctypes.c_double)
    lib.mappu_rate_beatmap.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32,
        doubles, ctypes.c_size_t, doubles, ctypes.c_size_t,
    ]
    lib.mappu_rate_beatmap.restype = ctypes.c_int32
    lib.mappu_rate_fields.argtypes = []
    lib.mappu_rate_fields.restype = ctypes.c_uint64
    lib.blood_last_trap_msg.argtypes = []
    lib.blood_last_trap_msg.restype = ctypes.c_char_p
    if lib.mappu_rate_fields() != _N_FIELDS:
        raise ImportError(f"{path} was built from a different version of mappu_core")
    _bind_mappu_core(lib)
    return lib


def _bind_mappu_core(lib: ctypes.CDLL) -> None:
    """Bind optional unified Mappu beatmap/physics/scoring symbols exported by mappu_core.blood."""
    if not hasattr(lib, "mappu_valid_polar_masks"):
        return
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    f64p = ctypes.POINTER(ctypes.c_double)
    i32p = ctypes.POINTER(ctypes.c_int32)

    lib.mappu_encode_cursor_state.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        f32p, ctypes.c_size_t,
    ]
    lib.mappu_encode_cursor_state.restype = ctypes.c_int32

    lib.mappu_valid_polar_masks.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        u8p, ctypes.c_size_t, u8p, ctypes.c_size_t,
    ]
    lib.mappu_valid_polar_masks.restype = ctypes.c_int32

    lib.mappu_valid_slider_exit_mask.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, u8p, ctypes.c_size_t,
    ]
    lib.mappu_valid_slider_exit_mask.restype = ctypes.c_int32

    lib.mappu_decode_slider_curve.argtypes = [
        ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        f64p, ctypes.c_size_t,
    ]
    lib.mappu_decode_slider_curve.restype = ctypes.c_int32

    lib.mappu_advance_slider_cursor.argtypes = [
        ctypes.c_double, ctypes.c_double, f64p, ctypes.c_size_t,
        ctypes.c_double, ctypes.c_int32, ctypes.c_double,
        f64p, ctypes.c_size_t,
    ]
    lib.mappu_advance_slider_cursor.restype = ctypes.c_int32

    lib.mappu_reconstruct_slider_anchors.argtypes = [
        ctypes.c_double, ctypes.c_double, f64p, ctypes.c_size_t,
        ctypes.c_double, i32p, ctypes.c_size_t,
    ]
    lib.mappu_reconstruct_slider_anchors.restype = ctypes.c_int32

    lib.mappu_score_candidate.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        f64p, ctypes.c_size_t,
    ]
    lib.mappu_score_candidate.restype = ctypes.c_int32


@lru_cache(maxsize=1)
def _mappu_core_lib() -> ctypes.CDLL | None:
    try:
        lib = _library()
    except ImportError:
        return None
    return lib if hasattr(lib, "mappu_valid_polar_masks") else None


def blood_encode_cursor_state(
    ex: float, ey: float, theta: float, prev_kind: int, prev_odd_rep: bool, prev_dist_px: float
):
    lib = _mappu_core_lib()
    if lib is None:
        return None
    import numpy as np
    out = np.empty(46, dtype=np.float32)
    st = lib.mappu_encode_cursor_state(
        float(ex), float(ey), float(theta), int(prev_kind), int(bool(prev_odd_rep)), float(prev_dist_px),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 46,
    )
    return out if st == _OK else None


def blood_valid_polar_masks(
    ex: float,
    ey: float,
    theta: float,
    dt_tail_ms: float,
    prev_was_slider: bool,
    margin: float,
    apply_physics: bool,
):
    lib = _mappu_core_lib()
    if lib is None:
        return None
    import numpy as np
    out_dist = np.empty(96, dtype=np.uint8)
    out_pair = np.empty((96, 72), dtype=np.uint8)
    st = lib.mappu_valid_polar_masks(
        float(ex), float(ey), float(theta), float(dt_tail_ms),
        int(bool(prev_was_slider)), float(margin), int(bool(apply_physics)),
        out_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 96,
        out_pair.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 96 * 72,
    )
    if st != _OK:
        return None
    return out_dist.astype(bool), out_pair.astype(bool)


def blood_valid_slider_exit_mask(
    hx: float, hy: float, theta_in: float, pixel_length: float, margin: float
):
    lib = _mappu_core_lib()
    if lib is None:
        return None
    import numpy as np
    out = np.empty(72, dtype=np.uint8)
    st = lib.mappu_valid_slider_exit_mask(
        float(hx), float(hy), float(theta_in), float(pixel_length), float(margin),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 72,
    )
    return out.astype(bool) if st == _OK else None


def blood_decode_slider_curve(
    theta_in: float,
    exit_ang_bin: int,
    chord_ratio_bin: int,
    c1_along_bin: int,
    c1_perp_bin: int,
    c2_along_bin: int,
    c2_perp_bin: int,
):
    lib = _mappu_core_lib()
    if lib is None:
        return None
    import numpy as np
    out = np.empty(7, dtype=np.float64)
    st = lib.mappu_decode_slider_curve(
        float(theta_in), int(exit_ang_bin), int(chord_ratio_bin),
        int(c1_along_bin), int(c1_perp_bin), int(c2_along_bin), int(c2_perp_bin),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 7,
    )
    if st != _OK:
        return None
    return out[:6].astype(np.float32).reshape(3, 2), float(out[6])


def blood_advance_slider_cursor(
    hx: float, hy: float, u_vec, pixel_length: float, repeats: int, theta_in: float
):
    lib = _mappu_core_lib()
    if lib is None:
        return None
    import numpy as np
    u = np.ascontiguousarray(u_vec, dtype=np.float64).reshape(6)
    out = np.empty(3, dtype=np.float64)
    st = lib.mappu_advance_slider_cursor(
        float(hx), float(hy),
        u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 6,
        float(pixel_length), int(repeats), float(theta_in),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 3,
    )
    if st != _OK:
        return None
    return float(out[0]), float(out[1]), float(out[2])


def blood_reconstruct_slider_anchors(hx: float, hy: float, u_vec, pixel_length: float):
    lib = _mappu_core_lib()
    if lib is None:
        return None
    import numpy as np
    u = np.ascontiguousarray(u_vec, dtype=np.float64).reshape(6)
    out = np.empty(6, dtype=np.int32)
    count = lib.mappu_reconstruct_slider_anchors(
        float(hx), float(hy),
        u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 6,
        float(pixel_length),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 6,
    )
    if count <= 0:
        return None
    pts = [(int(out[2 * i]), int(out[2 * i + 1])) for i in range(count)]
    return ("L" if count == 1 else "B"), pts


def blood_score_candidate(
    osu: str | bytes,
    *,
    target_sr: float,
    circle_size: float,
    lazer: bool = True,
) -> tuple[Rating, float, float] | None:
    """Rate a candidate `.osu` AND compute `(Rating, consec_ov1r, composite_score)` in one Blood call."""
    lib = _mappu_core_lib()
    if lib is None:
        return None
    data = osu.encode("utf-8", "surrogatepass") if isinstance(osu, str) else bytes(osu)
    out = (ctypes.c_double * (_N_FIELDS + 2))()
    status = lib.mappu_score_candidate(
        data, len(data), float(target_sr), float(circle_size), int(bool(lazer)), out, _N_FIELDS + 2,
    )
    if status != _OK:
        return None
    rating = Rating(*out[:_N_FIELDS])
    return rating, float(out[_N_FIELDS]), float(out[_N_FIELDS + 1])


def _rate_beatmap_rosu_pp_py(
    osu: str | bytes,
    *,
    clock_rates: Sequence[float] = (1.0,),
    lazer: bool = True,
    hidden: bool = False,
) -> list[Rating]:
    """Cross-platform fallback using `rosu-pp-py` (`drobson03/rosu-pp-py@lazer-20260706`)."""
    import math
    import rosu_pp_py as rosu  # type: ignore[import-not-found]

    data = osu.encode("utf-8", "surrogatepass") if isinstance(osu, str) else bytes(osu)
    try:
        bm = rosu.Beatmap(bytes=data)
    except TypeError:
        bm = rosu.Beatmap(content=data.decode("utf-8", "replace"))
    except Exception as exc:
        raise RosuError(f"rosu-pp-py could not parse beatmap: {exc}") from exc

    mode = getattr(bm, "mode", 0)
    osu_mode = getattr(getattr(rosu, "GameMode", None), "Osu", 0)
    if mode not in (0, osu_mode):
        raise RosuError("only osu!standard beatmaps are supported")

    n_circles = float(getattr(bm, "n_circles", 0) or 0)
    n_sliders = float(getattr(bm, "n_sliders", 0) or 0)
    n_spinners = float(getattr(bm, "n_spinners", 0) or 0)

    def _f(obj, name: str, default: float = 0.0) -> float:
        val = getattr(obj, name, default)
        if callable(val):
            val = val()
        return float(val) if val is not None else default

    results: list[Rating] = []
    for rate in clock_rates:
        options = dict(lazer=bool(lazer), mods="HD" if hidden else "", clock_rate=float(rate))
        try:
            difficulty = rosu.Difficulty(**options)
            diff = difficulty.calculate(bm)
            perf = rosu.Performance(**options).calculate(diff)
        except TypeError:
            options.pop("lazer", None)
            difficulty = rosu.Difficulty(**options)
            diff = difficulty.calculate(bm)
            perf = rosu.Performance(**options).calculate(diff)
        except Exception as exc:
            raise RosuError(f"rosu-pp-py failed to rate beatmap: {exc}") from exc

        max_aim_s = mean_aim_s = max_spd_s = mean_spd_s = 0.0
        try:
            strains = difficulty.strains(bm)
            aim_arr = [float(s) for s in (getattr(strains, "aim", []) or []) if math.isfinite(s)]
            spd_arr = [float(s) for s in (getattr(strains, "speed", []) or []) if math.isfinite(s)]
            if aim_arr:
                max_aim_s = max(aim_arr)
                mean_aim_s = sum(aim_arr) / len(aim_arr)
            if spd_arr:
                max_spd_s = max(spd_arr)
                mean_spd_s = sum(spd_arr) / len(spd_arr)
        except Exception:
            pass

        results.append(
            Rating(
                stars=_f(diff, "stars"),
                aim=_f(diff, "aim"),
                speed=_f(diff, "speed"),
                reading=_f(diff, "reading"),
                n_circles=_f(diff, "n_circles", n_circles),
                n_sliders=_f(diff, "n_sliders", n_sliders),
                n_spinners=_f(diff, "n_spinners", n_spinners),
                max_combo=_f(diff, "max_combo"),
                pp=_f(perf, "pp"),
                pp_aim=_f(perf, "pp_aim"),
                pp_speed=_f(perf, "pp_speed"),
                pp_accuracy=_f(perf, "pp_accuracy"),
                pp_reading=_f(perf, "pp_reading"),
                max_aim_strain=max_aim_s,
                mean_aim_strain=mean_aim_s,
                max_speed_strain=max_spd_s,
                mean_speed_strain=mean_spd_s,
                speed_note_count=_f(diff, "speed_note_count"),
                reading_difficult_note_count=_f(diff, "reading_difficult_note_count"),
                aim_difficult_slider_count=_f(diff, "aim_difficult_slider_count"),
            )
        )
    return results


def active_backend() -> str:
    """Return `'blood'` if the native Blood library loads, `'rosu-pp-py'` if the PyPI wheel is available, else `'none'`."""
    try:
        _library()
        return "blood"
    except ImportError:
        try:
            import rosu_pp_py  # noqa: F401
            return "rosu-pp-py"
        except ImportError:
            return "none"


def rate_beatmap(
    osu: str | bytes,
    *,
    clock_rates: Sequence[float] = (1.0,),
    lazer: bool = True,
    hidden: bool = False,
) -> list[Rating]:
    """Rate the text of a .osu file once per clock rate. Raises RosuError if it cannot be rated."""
    try:
        lib = _library()
    except ImportError as blood_err:
        try:
            return _rate_beatmap_rosu_pp_py(osu, clock_rates=clock_rates, lazer=lazer, hidden=hidden)
        except ImportError:
            raise blood_err from None

    data = osu.encode("utf-8", "surrogatepass") if isinstance(osu, str) else bytes(osu)
    n = len(clock_rates)
    rates = (ctypes.c_double * n)(*clock_rates)
    out = (ctypes.c_double * (n * _N_FIELDS))()
    status = lib.mappu_rate_beatmap(data, len(data), lazer, hidden, rates, n, out, len(out))
    if status == _UNSUPPORTED_MODE:
        raise RosuError("only osu!standard beatmaps are supported")
    if status == 0:
        raise RosuError((lib.blood_last_trap_msg() or b"unknown trap").decode("utf-8", "replace"))
    if status != _OK:
        raise RosuError(f"rosu-pp refused the arguments (status {status})")
    return [Rating(*out[i * _N_FIELDS:(i + 1) * _N_FIELDS]) for i in range(n)]
