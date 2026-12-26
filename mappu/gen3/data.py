"""Zero-download 30-shard stereo joiner, local osu!lazer RQL loader, and Gen-3 batch collator."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from slider import Beatmap
import torch
from torch.utils.data import Dataset

from mappu.beatmap.metrics import compute_beatmap_metrics
from mappu.conditioning.auxiliary import _file_digest
from mappu.gen3.schema import (
    ANGLE_VOCAB,
    C_PERP_VOCAB,
    CURSOR_STATE_DIM,
    DELTA_EOS,
    DELTA_SKIP_48,
    SLIDER_EXIT_VOCAB,
    Gen3Sequence,
    encode_beatmap_to_gen3,
    encode_joined_shards_to_gen3,
)
from mappu.placement.data import (
    SONG_STEM_DIM,
    resolve_lazer_index_dir,
    split_records_by_song,
)
from mappu.placement.schema import GLOBAL_COND_DIM
from mappu.placement.styles import (
    MAPPER_VOCAB_SIZE,
    TAG_DIM,
    hash_mapper_id,
    load_beatmapset_tags_map,
)
from mappu.rhythm.audio_spec import AUDIO_SPEC_DIM, SPEC_INT8_SCALE, sample_spec_3tap_int8
from mappu.rhythm.data import SONG_TOPLINE_DIM, SongFeatureStore
from mappu.rhythm.grid import GRID_COND_DIM, SLOTS_PER_BEAT

DEFAULT_S1_SHARD_DIR = Path.home() / ".cache" / "mappu" / "rhythm" / "web_shards_v2_snap24"
DEFAULT_S2_SHARD_DIR = Path.home() / ".cache" / "mappu" / "placement" / "web_shards"
DEFAULT_GEN3_SHARD_DIR = Path.home() / ".cache" / "mappu" / "gen3" / "web_shards_v1"
DEFAULT_GEN3_LAZER_CACHE = Path.home() / ".cache" / "mappu" / "gen3" / "lazer_rql_v1.pt"


def _seq_to_compact_dict(seq: Gen3Sequence) -> dict[str, Any]:
    """Serialize `Gen3Sequence` into compact numpy dtypes (~30 KB per song)."""
    return {
        "slot_time_ms": seq.slot_time_ms.astype(np.float32),
        "beat_pos": seq.beat_pos.astype(np.float32),
        "grid_cond": seq.grid_cond.astype(np.float16),
        "redlines": seq.redlines,
        "prev_end_slot": seq.prev_end_slot.astype(np.int32),
        "cur_start_slot": seq.cur_start_slot.astype(np.int32),
        "step_beat_pos": seq.step_beat_pos.astype(np.float32),
        "cursor_state": seq.cursor_state.astype(np.float16),
        "delta_tok": seq.delta_tok.astype(np.int16),
        "type_nc": seq.type_nc.astype(np.uint8),
        "span_tok": seq.span_tok.astype(np.uint8),
        "repeat_tok": seq.repeat_tok.astype(np.uint8),
        "sv_tok": seq.sv_tok.astype(np.uint8),
        "dist_tok": seq.dist_tok.astype(np.uint8),
        "angle_tok": seq.angle_tok.astype(np.uint8),
        "exit_ang_tok": seq.exit_ang_tok.astype(np.uint8),
        "chord_ratio_tok": seq.chord_ratio_tok.astype(np.uint8),
        "c1_along_tok": seq.c1_along_tok.astype(np.uint8),
        "c1_perp_tok": seq.c1_perp_tok.astype(np.uint8),
        "c2_along_tok": seq.c2_along_tok.astype(np.uint8),
        "c2_perp_tok": seq.c2_perp_tok.astype(np.uint8),
        "dist_res": seq.dist_res.astype(np.float16),
        "angle_res": seq.angle_res.astype(np.float16),
        "is_obj": seq.is_obj.astype(np.bool_),
        "is_placed": seq.is_placed.astype(np.bool_),
        "is_moving": seq.is_moving.astype(np.bool_),
        "is_slider": seq.is_slider.astype(np.bool_),
        "is_spinner": seq.is_spinner.astype(np.bool_),
        "global_cond": seq.global_cond.astype(np.float32),
        "circle_size": float(seq.circle_size),
        "approach_rate": float(seq.approach_rate),
        "overall_difficulty": float(seq.overall_difficulty),
        "hp_drain_rate": float(seq.hp_drain_rate),
        "slider_multiplier": float(seq.slider_multiplier),
        "target_sr": float(seq.target_sr),
        "aim_sr": float(seq.aim_sr),
        "speed_sr": float(seq.speed_sr),
        "beatmap_id": int(seq.beatmap_id),
        "beatmap_set_id": int(seq.beatmap_set_id),
        "user_id": int(seq.user_id),
        "mapper_id": int(seq.mapper_id),
        "tag_vec": (
            seq.tag_vec.astype(np.float16)
            if seq.tag_vec is not None
            else np.zeros(TAG_DIM, dtype=np.float16)
        ),
        "audio_digest": str(seq.audio_digest),
        "audio_path": str(seq.audio_path),
        "beatmap_path": str(seq.beatmap_path),
        "song_key": str(seq.song_key),
    }


def _join_one_shard(args: tuple[str, str, str]) -> tuple[str, int]:
    s1_path_s, s2_path_s, out_path_s = args
    out_path = Path(out_path_s)
    if out_path.is_file():
        d = torch.load(out_path, weights_only=False)
        return out_path.name, len(d["records"])

    d1 = torch.load(s1_path_s, weights_only=False)
    d2 = torch.load(s2_path_s, weights_only=False)
    m1 = {int(r["beatmap_id"]): r for r in d1["records"]}
    m2 = {int(r["beatmap_id"]): r for r in d2}

    records: list[dict[str, Any]] = []
    for bid in sorted(set(m1) & set(m2)):
        seq = encode_joined_shards_to_gen3(m1[bid], m2[bid])
        if seq is not None and seq.n_steps >= 10:
            records.append(_seq_to_compact_dict(seq))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save({"records": records, "songs_source": str(s1_path_s)}, tmp)
    tmp.replace(out_path)
    return out_path.name, len(records)


def build_joined_gen3_shards(
    s1_dir: str | Path = DEFAULT_S1_SHARD_DIR,
    s2_dir: str | Path = DEFAULT_S2_SHARD_DIR,
    out_dir: str | Path = DEFAULT_GEN3_SHARD_DIR,
    *,
    num_shards: int = 30,
    workers: int = 6,
) -> list[Path]:
    """Build Gen-3 stereo shard files in seconds by joining cached Stage 1 + Stage 2 shards.

    Avoids duplicating 8 GB of stereo audio tensors on disk by pointing `songs_source` to the
    corresponding Stage 1 `web_shards_v2_snap24` shard file.
    """
    s1_dir = Path(s1_dir)
    s2_dir = Path(s2_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, str]] = []
    out_paths: list[Path] = []
    for idx in range(num_shards):
        name = f"original_data-{idx:06d}.pt"
        p1 = s1_dir / name
        p2 = s2_dir / name
        if p1.is_file() and p2.is_file():
            po = out_dir / name
            tasks.append((str(p1), str(p2), str(po)))
            out_paths.append(po)

    if not tasks:
        raise FileNotFoundError(f"No matching shards found in {s1_dir} and {s2_dir}")

    total_maps = 0
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            _, cnt = _join_one_shard(t)
            total_maps += cnt
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_join_one_shard, t) for t in tasks]
            for fut in as_completed(futs):
                _, cnt = fut.result()
                total_maps += cnt

    print(f"[Gen3] Joined {len(out_paths)} stereo shards ({total_maps:,} maps) in {out_dir}", flush=True)
    return sorted(out_paths)


def _parse_one_lazer_row(row_dict: dict[str, Any]) -> dict[str, Any] | None:
    osu_path = Path(row_dict["beatmap_path"])
    audio_path = Path(row_dict["audio_path"])
    if not osu_path.is_file() or not audio_path.is_file():
        return None
    try:
        raw_text = osu_path.read_text(encoding="utf-8-sig").lstrip("\ufeff")
        bm = Beatmap.parse(raw_text)
    except Exception:
        return None
    if bm.mode != 0:
        return None

    sr = float(row_dict["sr"])
    aim_sr = float(row_dict.get("aim_sr", 0.0))
    speed_sr = float(row_dict.get("speed_sr", 0.0))
    if row_dict.get("use_rosu", True):
        m = compute_beatmap_metrics(content=raw_text, lazer=True, compute_speeds=False, include_strains=False)
        if m is not None and m.stars > 0.0:
            sr, aim_sr, speed_sr = float(m.stars), float(m.aim), float(m.speed)

    dig = _file_digest(str(audio_path.resolve()), 1.0)
    seq = encode_beatmap_to_gen3(
        bm,
        target_sr=sr,
        aim_sr=aim_sr,
        speed_sr=speed_sr,
        year=float(row_dict.get("year", 2022.0)),
        beatmap_id=int(row_dict.get("beatmap_id", 0)),
        beatmap_set_id=int(row_dict.get("beatmap_set_id", 0)),
        user_id=int(row_dict.get("user_id", 0)),
        mapper_id=int(row_dict.get("mapper_id", 0)),
        tag_vec=row_dict.get("tag_vec"),
        audio_digest=dig,
        audio_path=str(audio_path),
        beatmap_path=str(osu_path),
    )
    if seq is None or seq.n_steps < 10:
        return None
    return _seq_to_compact_dict(seq)


def _resolve_default_lazer_dir(lazer_dir: str | Path | None) -> Path:
    if lazer_dir is not None:
        return resolve_lazer_index_dir(lazer_dir)
    for cache_name in ("mappu", "mapperatorinator"):
        base = Path.home() / ".cache" / cache_name / "lazer"
        cands = sorted(base.glob("*/metadata.parquet"))
        if cands:
            return cands[-1].parent
    raise FileNotFoundError(f"No osu!lazer metadata.parquet found under {Path.home() / '.cache' / 'mappu' / 'lazer'}")


def load_lazer_gen3_records(
    lazer_dir: str | Path | None = None,
    *,
    cache_path: str | Path | None = DEFAULT_GEN3_LAZER_CACHE,
    ranked_statuses: Sequence[int] = (1, 2, 3, 4),
    min_sr: float = 2.0,
    max_sr: float = 9.5,
    workers: int = 6,
) -> list[dict[str, Any]]:
    """Load local osu!lazer R/Q/L beatmaps into cached `Gen3Sequence` records."""
    cpath = Path(cache_path) if cache_path else None
    if cpath is not None and cpath.is_file():
        records = torch.load(cpath, weights_only=False)
        print(f"[Gen3] Loaded {len(records):,} cached local RQL records from {cpath}", flush=True)
        return records

    idx_dir = _resolve_default_lazer_dir(lazer_dir)
    meta_path = idx_dir / "metadata.parquet"
    df = pd.read_parquet(meta_path)
    if "ModeInt" in df.columns:
        df = df[df["ModeInt"] == 0]
    if ranked_statuses and "Ranked" in df.columns:
        df = df[df["Ranked"].isin(list(ranked_statuses))]

    sr_col = "DifficultyRating" if "DifficultyRating" in df.columns else "StarRating"
    if sr_col in df.columns:
        df = df[(df[sr_col] >= min_sr) & (df[sr_col] <= max_sr)]
    tags_map = load_beatmapset_tags_map()
    zero_tags = np.zeros((TAG_DIM,), dtype=np.float16)

    rows: list[dict[str, Any]] = []
    for row in df.itertuples():
        folder = str(getattr(row, "BeatmapSetFolder", "") or "")
        bm_file = str(getattr(row, "BeatmapFile", "") or "")
        au_file = str(getattr(row, "AudioFile", "") or "")
        bm_path = idx_dir / "data" / folder / bm_file if folder else Path(bm_file)
        au_path = idx_dir / "data" / folder / au_file if (folder and au_file) else Path(au_file)
        if not bm_path.is_file() or not au_path.is_file():
            continue
        sub = getattr(row, "SubmittedDate", None)
        year = 2022.0
        if sub is not None and pd.notna(sub):
            try:
                year = float(pd.Timestamp(sub).year)
            except Exception:
                year = 2022.0
        set_id = int(getattr(row, "BeatmapSetId", 0) or 0)
        uid = int(getattr(row, "UserId", 0) or 0)
        rows.append({
            "beatmap_path": str(bm_path),
            "audio_path": str(au_path),
            "sr": float(getattr(row, sr_col, 5.0) or 5.0),
            "aim_sr": float(getattr(row, "AimRating", 0.0) or 0.0),
            "speed_sr": float(getattr(row, "SpeedRating", 0.0) or 0.0),
            "year": year,
            "beatmap_id": int(getattr(row, "BeatmapId", 0) or 0),
            "beatmap_set_id": set_id,
            "user_id": uid,
            "mapper_id": hash_mapper_id(uid),
            "tag_vec": tags_map.get(set_id, zero_tags),
        })

    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for res in pool.map(_parse_one_lazer_row, rows, chunksize=16):
            if res is not None:
                records.append(res)

    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".pt.tmp")
        torch.save(records, tmp)
        tmp.replace(cpath)
    print(f"[Gen3] Built {len(records):,} local RQL records -> {cpath}", flush=True)
    return records


def _apply_dihedral_augment(
    cursor: np.ndarray,
    angle_tok: np.ndarray,
    angle_res: np.ndarray,
    exit_ang_tok: np.ndarray,
    c1_perp_tok: np.ndarray,
    c2_perp_tok: np.ndarray,
    *,
    flip_h: bool,
    flip_v: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 4-way dihedral playfield symmetry (identity, H-flip, V-flip, 180° rot) in polar coordinates."""
    if not flip_h and not flip_v:
        return cursor, angle_tok, angle_res, exit_ang_tok, c1_perp_tok, c2_perp_tok

    cs = cursor.copy()
    ang = angle_tok.copy()
    ares = angle_res.copy()
    ex_a = exit_ang_tok.copy()
    c1p = c1_perp_tok.copy()
    c2p = c2_perp_tok.copy()

    # Cursor state layout:
    # 0: nx, 1: ny, 2: cos(th), 3: sin(th)
    # 4: w_left, 5: w_right, 6: w_top, 7: w_bot
    # 8: center_fwd, 9: center_left, 10: center_dist
    # 11..15: kind_oh, 16: odd_rep, 17: log_prev_dist
    # 18..24: sin(px), 25..31: cos(px), 32..38: sin(py), 39..45: cos(py)
    if flip_h:
        cs[:, 0] = -cs[:, 0]
        cs[:, 2] = -cs[:, 2]
        cs[:, 4], cs[:, 5] = cs[:, 5].copy(), cs[:, 4].copy()
        cs[:, 18:25] = -cs[:, 18:25]
    if flip_v:
        cs[:, 1] = -cs[:, 1]
        cs[:, 3] = -cs[:, 3]
        cs[:, 6], cs[:, 7] = cs[:, 7].copy(), cs[:, 6].copy()
        cs[:, 32:39] = -cs[:, 32:39]

    # Single reflection reverses orientation -> negate center_left and all signed relative angles
    if flip_h ^ flip_v:
        cs[:, 9] = -cs[:, 9]
        ang = (ANGLE_VOCAB - ang) % ANGLE_VOCAB
        ares = -ares
        ex_a = (SLIDER_EXIT_VOCAB - ex_a) % SLIDER_EXIT_VOCAB
        c1p = (C_PERP_VOCAB - 1) - c1p
        c2p = (C_PERP_VOCAB - 1) - c2p

    return cs, ang, ares, ex_a, c1p, c2p


def _apply_cursor_noise(cursor: np.ndarray, rng: np.random.Generator, prob: float = 0.30) -> np.ndarray:
    """Apply mild rollout-correction jitter (±5 px, ±4°) to fed-in cursor states during training."""
    if prob <= 0.0:
        return cursor
    L = len(cursor)
    mask = rng.random(L) < prob
    if not mask.any():
        return cursor
    cs = cursor.copy()
    m = mask.astype(np.float32)
    dx_n = rng.normal(0.0, 5.0 / 256.0, size=L).astype(np.float32) * m
    dy_n = rng.normal(0.0, 5.0 / 192.0, size=L).astype(np.float32) * m
    dth = rng.normal(0.0, math.radians(4.0), size=L).astype(np.float32) * m

    cs[:, 0] = np.clip(cs[:, 0] + dx_n, -1.0, 1.0)
    cs[:, 1] = np.clip(cs[:, 1] + dy_n, -1.0, 1.0)
    c_old, s_old = cs[:, 2].copy(), cs[:, 3].copy()
    cd, sd = np.cos(dth), np.sin(dth)
    cs[:, 2] = c_old * cd - s_old * sd
    cs[:, 3] = s_old * cd + c_old * sd
    cs[:, 4] = np.clip(cs[:, 4] + 0.5 * dx_n, 0.0, 1.0)
    cs[:, 5] = np.clip(cs[:, 5] - 0.5 * dx_n, 0.0, 1.0)
    cs[:, 6] = np.clip(cs[:, 6] + 0.5 * dy_n, 0.0, 1.0)
    cs[:, 7] = np.clip(cs[:, 7] - 0.5 * dy_n, 0.0, 1.0)
    return cs


class Gen3Dataset(Dataset):
    """Full-song Gen-3 dataset supporting both chunked web shards and local RQL `SongFeatureStore`."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        *,
        song_specs: dict[str, tuple[torch.Tensor, float]] | None = None,
        feature_store: SongFeatureStore | None = None,
        max_slots: int = 8192,
        max_steps: int = 1536,
        augment: bool = False,
        seed: int = 42,
    ):
        self.records = list(records)
        self.song_specs = song_specs or {}
        self.feature_store = feature_store
        # Ensure max_slots is a multiple of SLOTS_PER_BEAT (12)
        self.max_slots = max(SLOTS_PER_BEAT * 4, (int(max_slots) // SLOTS_PER_BEAT) * SLOTS_PER_BEAT)
        self.max_steps = int(max_steps)
        self.augment = bool(augment)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _get_audio_features(self, rec: dict[str, Any], slot_time_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        T = len(slot_time_ms)
        spec_arr: np.ndarray | None = None
        stems_arr: np.ndarray | None = None
        topline_arr: np.ndarray | None = None

        sk = rec.get("song_key", "")
        if sk and sk in self.song_specs:
            spec_i8, dur_ms = self.song_specs[sk]
            spec_arr = (
                sample_spec_3tap_int8(spec_i8, dur_ms, slot_time_ms).astype(np.float32)
                * (1.0 / float(SPEC_INT8_SCALE))
            )
        elif self.feature_store is not None:
            dig = rec.get("audio_digest", "")
            ap = rec.get("audio_path", "")
            if self.feature_store.use_spec:
                spec_arr = self.feature_store.sample_spec(dig, slot_time_ms, audio_path=ap)
            if self.feature_store.use_stems or self.feature_store.use_topline:
                stems_arr, topline_arr = self.feature_store.sample_features(dig, slot_time_ms)

        if spec_arr is None:
            spec_arr = np.zeros((T, AUDIO_SPEC_DIM), dtype=np.float32)
        elif isinstance(spec_arr, torch.Tensor):
            spec_arr = spec_arr.float().cpu().numpy()
        if isinstance(stems_arr, torch.Tensor):
            stems_arr = stems_arr.float().cpu().numpy()
        if isinstance(topline_arr, torch.Tensor):
            topline_arr = topline_arr.float().cpu().numpy()
        return spec_arr, stems_arr, topline_arr

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        slot_time = np.asarray(rec["slot_time_ms"], dtype=np.float32)
        beat_pos = np.nan_to_num(np.asarray(rec["beat_pos"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        grid_cond = np.clip(
            np.nan_to_num(np.asarray(rec["grid_cond"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
            -50.0,
            50.0,
        )
        T_full = len(slot_time)

        prev_end = np.asarray(rec["prev_end_slot"], dtype=np.int32)
        cur_start = np.asarray(rec["cur_start_slot"], dtype=np.int32)
        step_bp = np.nan_to_num(np.asarray(rec["step_beat_pos"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        cursor = np.clip(
            np.nan_to_num(np.asarray(rec["cursor_state"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
            -50.0,
            50.0,
        )

        delta_tok = np.asarray(rec["delta_tok"], dtype=np.int64)
        type_nc = np.asarray(rec["type_nc"], dtype=np.int64)
        span_tok = np.asarray(rec["span_tok"], dtype=np.int64)
        repeat_tok = np.asarray(rec["repeat_tok"], dtype=np.int64)
        sv_tok = np.asarray(rec["sv_tok"], dtype=np.int64)
        dist_tok = np.asarray(rec["dist_tok"], dtype=np.int64)
        angle_tok = np.asarray(rec["angle_tok"], dtype=np.int64)
        exit_ang_tok = np.asarray(rec["exit_ang_tok"], dtype=np.int64)
        chord_ratio_tok = np.asarray(rec["chord_ratio_tok"], dtype=np.int64)
        c1_along_tok = np.asarray(rec["c1_along_tok"], dtype=np.int64)
        c1_perp_tok = np.asarray(rec["c1_perp_tok"], dtype=np.int64)
        c2_along_tok = np.asarray(rec["c2_along_tok"], dtype=np.int64)
        c2_perp_tok = np.asarray(rec["c2_perp_tok"], dtype=np.int64)
        dist_res = np.asarray(rec["dist_res"], dtype=np.float32)
        angle_res = np.asarray(rec["angle_res"], dtype=np.float32)
        is_obj = np.asarray(rec["is_obj"], dtype=np.bool_)
        is_placed = np.asarray(rec["is_placed"], dtype=np.bool_)
        is_moving = np.asarray(rec["is_moving"], dtype=np.bool_)
        is_slider = np.asarray(rec["is_slider"], dtype=np.bool_)
        is_spinner = np.asarray(rec["is_spinner"], dtype=np.bool_)

        L_full = len(delta_tok)
        slot_offset = 0

        # If a marathon song exceeds max_slots or max_steps, crop a contiguous window cleanly
        if T_full > self.max_slots or L_full > self.max_steps:
            if T_full > self.max_slots:
                max_start_beat = max(0, (T_full - self.max_slots) // SLOTS_PER_BEAT)
                start_beat = int(self._rng.integers(0, max_start_beat + 1)) if self.augment else 0
                slot_offset = start_beat * SLOTS_PER_BEAT
                slot_end = min(T_full, slot_offset + self.max_slots)
            else:
                slot_offset = 0
                slot_end = T_full

            # Select steps whose start and prev_end fall inside [slot_offset, slot_end)
            keep = np.where((prev_end >= slot_offset) & (cur_start < slot_end))[0]
            if len(keep) < 4:
                slot_offset = 0
                slot_end = min(T_full, self.max_slots)
                keep = np.where((prev_end >= 0) & (cur_start < slot_end))[0]
            if len(keep) > self.max_steps:
                s0 = int(self._rng.integers(0, len(keep) - self.max_steps + 1)) if self.augment else 0
                keep = keep[s0 : s0 + self.max_steps]

            slot_time = slot_time[slot_offset:slot_end]
            beat_pos = beat_pos[slot_offset:slot_end]
            grid_cond = grid_cond[slot_offset:slot_end]

            prev_end = np.clip(prev_end[keep] - slot_offset, 0, len(slot_time) - 1)
            cur_start = np.clip(cur_start[keep] - slot_offset, 0, len(slot_time) - 1)
            step_bp = step_bp[keep]
            cursor = cursor[keep]
            delta_tok = delta_tok[keep]
            type_nc = type_nc[keep]
            span_tok = span_tok[keep]
            repeat_tok = repeat_tok[keep]
            sv_tok = sv_tok[keep]
            dist_tok = dist_tok[keep]
            angle_tok = angle_tok[keep]
            exit_ang_tok = exit_ang_tok[keep]
            chord_ratio_tok = chord_ratio_tok[keep]
            c1_along_tok = c1_along_tok[keep]
            c1_perp_tok = c1_perp_tok[keep]
            c2_along_tok = c2_along_tok[keep]
            c2_perp_tok = c2_perp_tok[keep]
            dist_res = dist_res[keep]
            angle_res = angle_res[keep]
            is_obj = is_obj[keep]
            is_placed = is_placed[keep]
            is_moving = is_moving[keep]
            is_slider = is_slider[keep]
            is_spinner = is_spinner[keep]

        if self.augment:
            flip_h = bool(self._rng.random() < 0.5)
            flip_v = bool(self._rng.random() < 0.5)
            cursor, angle_tok, angle_res, exit_ang_tok, c1_perp_tok, c2_perp_tok = _apply_dihedral_augment(
                cursor, angle_tok, angle_res, exit_ang_tok, c1_perp_tok, c2_perp_tok,
                flip_h=flip_h, flip_v=flip_v,
            )
            cursor = _apply_cursor_noise(cursor, self._rng, prob=0.30)

        spec_arr, stems_arr, topline_arr = self._get_audio_features(rec, slot_time)

        out = {
            "spec": spec_arr,
            "grid_cond": grid_cond,
            "beat_pos": beat_pos,
            "prev_end_slot": prev_end,
            "cur_start_slot": cur_start,
            "step_beat_pos": step_bp,
            "cursor_state": cursor,
            "delta_tok": delta_tok,
            "type_nc": type_nc,
            "span_tok": span_tok,
            "repeat_tok": repeat_tok,
            "sv_tok": sv_tok,
            "dist_tok": dist_tok,
            "angle_tok": angle_tok,
            "exit_ang_tok": exit_ang_tok,
            "chord_ratio_tok": chord_ratio_tok,
            "c1_along_tok": c1_along_tok,
            "c1_perp_tok": c1_perp_tok,
            "c2_along_tok": c2_along_tok,
            "c2_perp_tok": c2_perp_tok,
            "dist_res": dist_res,
            "angle_res": angle_res,
            "is_obj": is_obj,
            "is_placed": is_placed,
            "is_moving": is_moving,
            "is_slider": is_slider,
            "is_spinner": is_spinner,
            "global_cond": np.asarray(rec["global_cond"], dtype=np.float32),
            "mapper_id": int(rec.get("mapper_id", 0)),
            "tag_vec": np.asarray(rec.get("tag_vec", np.zeros(TAG_DIM, dtype=np.float32)), dtype=np.float32),
        }
        if stems_arr is not None:
            out["stems"] = stems_arr
        if topline_arr is not None:
            out["topline"] = topline_arr
        return out


def collate_gen3_batch(items: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad a batch of variable-length songs cleanly (T padded to multiple of 12 slots/beat)."""
    B = len(items)
    raw_T = max(len(x["beat_pos"]) for x in items)
    # Round T up to next multiple of SLOTS_PER_BEAT (12)
    T = int(((raw_T + SLOTS_PER_BEAT - 1) // SLOTS_PER_BEAT) * SLOTS_PER_BEAT)
    L = max(len(x["delta_tok"]) for x in items)

    has_stems = all("stems" in x for x in items)
    has_topline = all("topline" in x for x in items)

    spec = torch.zeros(B, T, AUDIO_SPEC_DIM, dtype=torch.float32)
    grid_cond = torch.zeros(B, T, GRID_COND_DIM, dtype=torch.float32)
    beat_pos = torch.zeros(B, T, dtype=torch.float32)
    slot_mask = torch.zeros(B, T, dtype=torch.bool)

    stems = torch.zeros(B, T, SONG_STEM_DIM, dtype=torch.float32) if has_stems else None
    topline = torch.zeros(B, T, SONG_TOPLINE_DIM, dtype=torch.float32) if has_topline else None

    prev_end_slot = torch.zeros(B, L, dtype=torch.long)
    cur_start_slot = torch.zeros(B, L, dtype=torch.long)
    step_beat_pos = torch.zeros(B, L, dtype=torch.float32)
    cursor_state = torch.zeros(B, L, CURSOR_STATE_DIM, dtype=torch.float32)
    step_mask = torch.zeros(B, L, dtype=torch.bool)

    int_keys = [
        "delta_tok", "type_nc", "span_tok", "repeat_tok", "sv_tok",
        "dist_tok", "angle_tok", "exit_ang_tok", "chord_ratio_tok",
        "c1_along_tok", "c1_perp_tok", "c2_along_tok", "c2_perp_tok",
    ]
    int_tensors = {k: torch.zeros(B, L, dtype=torch.long) for k in int_keys}
    dist_res = torch.zeros(B, L, dtype=torch.float32)
    angle_res = torch.zeros(B, L, dtype=torch.float32)

    bool_keys = ["is_obj", "is_placed", "is_moving", "is_slider", "is_spinner"]
    bool_tensors = {k: torch.zeros(B, L, dtype=torch.bool) for k in bool_keys}

    global_cond = torch.zeros(B, GLOBAL_COND_DIM, dtype=torch.float32)
    mapper_id = torch.zeros(B, dtype=torch.long)
    tag_vec = torch.zeros(B, TAG_DIM, dtype=torch.float32)

    for b, it in enumerate(items):
        t = len(it["beat_pos"])
        l = len(it["delta_tok"])
        spec[b, :t] = torch.from_numpy(it["spec"])
        grid_cond[b, :t] = torch.from_numpy(it["grid_cond"])
        beat_pos[b, :t] = torch.from_numpy(it["beat_pos"])
        slot_mask[b, :t] = True
        if stems is not None:
            stems[b, :t] = torch.from_numpy(it["stems"])
        if topline is not None:
            topline[b, :t] = torch.from_numpy(it["topline"])

        prev_end_slot[b, :l] = torch.from_numpy(it["prev_end_slot"]).long()
        cur_start_slot[b, :l] = torch.from_numpy(it["cur_start_slot"]).long()
        step_beat_pos[b, :l] = torch.from_numpy(it["step_beat_pos"])
        cursor_state[b, :l] = torch.from_numpy(it["cursor_state"])
        step_mask[b, :l] = True

        for k in int_keys:
            int_tensors[k][b, :l] = torch.from_numpy(it[k]).long()
        dist_res[b, :l] = torch.from_numpy(it["dist_res"])
        angle_res[b, :l] = torch.from_numpy(it["angle_res"])
        for k in bool_keys:
            bool_tensors[k][b, :l] = torch.from_numpy(it[k])

        global_cond[b] = torch.from_numpy(it["global_cond"])
        mapper_id[b] = int(it["mapper_id"])
        tag_vec[b] = torch.from_numpy(it["tag_vec"])

    batch: dict[str, torch.Tensor] = {
        "spec": spec,
        "grid_cond": grid_cond,
        "beat_pos": beat_pos,
        "slot_mask": slot_mask,
        "prev_end_slot": prev_end_slot,
        "cur_start_slot": cur_start_slot,
        "step_beat_pos": step_beat_pos,
        "cursor_state": cursor_state,
        "step_mask": step_mask,
        "dist_res": dist_res,
        "angle_res": angle_res,
        "global_cond": global_cond,
        "mapper_id": mapper_id,
        "tag_vec": tag_vec,
        **int_tensors,
        **bool_tensors,
    }
    if stems is not None:
        batch["stems"] = stems
    if topline is not None:
        batch["topline"] = topline
    return batch


def load_shard_chunk(shard_paths: Sequence[Path]) -> tuple[list[dict[str, Any]], dict[str, tuple[torch.Tensor, float]]]:
    """Load a chunk of Gen-3 shard files + their stereo 100 Hz audio specs (self-contained or joined)."""
    records: list[dict[str, Any]] = []
    songs: dict[str, tuple[torch.Tensor, float]] = {}
    for sp in shard_paths:
        d = torch.load(sp, weights_only=False)
        records.extend(d["records"])
        if "songs" in d and isinstance(d["songs"], dict):
            songs.update(d["songs"])
        elif d.get("songs_source"):
            src = Path(d["songs_source"])
            if src.is_file():
                d1 = torch.load(src, weights_only=False)
                songs.update(d1["songs"])
    return records, songs


class LengthBucketBatchSampler:
    """Groups songs of similar beat-grid length to eliminate ~50% padding waste, then shuffles batch order."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        batch_size: int,
        *,
        drop_last: bool = True,
        seed: int = 42,
    ):
        self.batch_size = max(1, int(batch_size))
        self.drop_last = bool(drop_last)
        rng = np.random.default_rng(seed)
        lengths = np.array([len(r["slot_time_ms"]) for r in records], dtype=np.float64)
        # Add ±10% jitter so epoch-to-epoch pairings vary while keeping similar lengths together
        noisy = lengths * (1.0 + rng.uniform(-0.10, 0.10, size=len(lengths)))
        order = np.argsort(noisy).tolist()
        batches = [
            order[i : i + self.batch_size]
            for i in range(0, len(order), self.batch_size)
            if (not self.drop_last or i + self.batch_size <= len(order))
        ]
        rng.shuffle(batches)
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)
