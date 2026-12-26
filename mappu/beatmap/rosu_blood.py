"""ctypes binding for the Blood port of rosu-pp in rosu-pp/rosu-pp-blood.

Rates osu!standard beatmaps for a perfect play, with no mods or with HD. The compiled
library is found through the ROSU_BLOOD_LIB environment variable, which the Nix flake sets.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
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


_BUNDLED_LIB = Path(__file__).with_name("librosu_blood.so")


def resolve_library_path() -> str:
    """Return ROSU_BLOOD_LIB if set, otherwise fall back to the bundled generic x86_64 librosu_blood.so."""
    env_path = os.environ.get("ROSU_BLOOD_LIB", "").strip()
    if env_path:
        return env_path
    if _BUNDLED_LIB.is_file():
        return str(_BUNDLED_LIB)
    raise ImportError(
        "ROSU_BLOOD_LIB is not set and bundled librosu_blood.so is missing; "
        "run inside `nix develop` or build rosu-pp/rosu-pp-blood"
    )


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    path = resolve_library_path()
    try:
        lib = ctypes.CDLL(path)
    except OSError as e:
        raise ImportError(f"Cannot load the rosu-pp library ({path}): {e}") from e
    doubles = ctypes.POINTER(ctypes.c_double)
    lib.rosu_blood_calculate.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32,
        doubles, ctypes.c_size_t, doubles, ctypes.c_size_t,
    ]
    lib.rosu_blood_calculate.restype = ctypes.c_int32
    lib.rosu_blood_fields.argtypes = []
    lib.rosu_blood_fields.restype = ctypes.c_uint64
    lib.blood_last_trap_msg.argtypes = []
    lib.blood_last_trap_msg.restype = ctypes.c_char_p
    if lib.rosu_blood_fields() != _N_FIELDS:
        raise ImportError(f"{path} was built from a different version of rosu-pp-blood")
    return lib


def rate_beatmap(
    osu: str | bytes,
    *,
    clock_rates: Sequence[float] = (1.0,),
    lazer: bool = True,
    hidden: bool = False,
) -> list[Rating]:
    """Rate the text of a .osu file once per clock rate. Raises RosuError if it cannot be rated."""
    lib = _library()
    data = osu.encode("utf-8", "surrogatepass") if isinstance(osu, str) else bytes(osu)
    n = len(clock_rates)
    rates = (ctypes.c_double * n)(*clock_rates)
    out = (ctypes.c_double * (n * _N_FIELDS))()
    status = lib.rosu_blood_calculate(data, len(data), lazer, hidden, rates, n, out, len(out))
    if status == _UNSUPPORTED_MODE:
        raise RosuError("only osu!standard beatmaps are supported")
    if status == 0:
        raise RosuError((lib.blood_last_trap_msg() or b"unknown trap").decode("utf-8", "replace"))
    if status != _OK:
        raise RosuError(f"rosu-pp refused the arguments (status {status})")
    return [Rating(*out[i * _N_FIELDS:(i + 1) * _N_FIELDS]) for i in range(n)]
