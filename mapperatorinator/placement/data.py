"""Local osu!lazer dataset loading, caching, optional song_stems pooling, and batch collation."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from safetensors.torch import load_file
import torch
from torch.utils.data import Dataset

from mapperatorinator.conditioning.auxiliary import SOURCES, VERSION, _file_digest
from mapperatorinator.dataset.lazer import index_lazer
from mapperatorinator.placement.schema import (
    GLOBAL_COND_DIM,
    OBJ_COND_DIM,
    OBJ_SLIDER,
    OBJ_SPINNER,
    TARGET_DIM,
    PlacementBeatmap,
    apply_flip_augmentation,
    extract_placement_beatmap,
)
from mapperatorinator.placement.styles import (
    MAPPER_VOCAB_SIZE,
    TAG_DIM,
    hash_mapper_id,
    load_beatmapset_tags_map,
)

SONG_STEM_DIM = SOURCES["song_stems"][2]  # 260


def resolve_lazer_index_dir(lazer_or_index: str | Path, *, use_rosu: bool = True) -> Path:
    """Resolve either an osu!lazer folder (with client.realm) or an already-indexed MMRS folder."""
    p = Path(lazer_or_index).expanduser().resolve()
    if (p / "metadata.parquet").is_file():
        return p
    if (p / "client.realm").is_file():
        return index_lazer(p, use_rosu=use_rosu)
    raise FileNotFoundError(f"Expected metadata.parquet or client.realm in {p}")


def pool_song_stems_for_objects(
    audio_path: str | Path,
    time_ms: np.ndarray,
    feature_dir: str | Path | None,
    *,
    half_window_ms: float = 35.0,
) -> tuple[np.ndarray, bool]:
    """Pool cached full-song BS-RoFormer `song_stems` (260-dim) around each object timestamp.

    Returns ``(feats_fp16 [N, 260], found_bool)``. Returns zeros and False when missing.
    """
    n = len(time_ms)
    if not feature_dir or not audio_path or not Path(audio_path).is_file():
        return np.zeros((n, SONG_STEM_DIM), dtype=np.float16), False

    try:
        digest = _file_digest(str(audio_path), 1.0)
        stem_path = Path(feature_dir) / f"v{VERSION}-song_stems-{SOURCES['song_stems'][1]}" / f"{digest}.safetensors"
        if not stem_path.is_file():
            return np.zeros((n, SONG_STEM_DIM), dtype=np.float16), False
        data = load_file(str(stem_path))
        track = data["features"].float()  # (T_song, 260)
        duration_ms = float(data["duration_ms"].item())
        t_song, dim = track.shape
        if t_song < 2 or dim != SONG_STEM_DIM or duration_ms <= 0.0:
            return np.zeros((n, SONG_STEM_DIM), dtype=np.float16), False
        fps = t_song / (duration_ms / 1000.0)
        rad = max(1, int(round((half_window_ms / 1000.0) * fps)))
        # Fast prefix-sum pooling over [idx - rad, idx + rad]
        csum = torch.zeros((t_song + 1, dim), dtype=torch.float32)
        torch.cumsum(track, dim=0, out=csum[1:])
        centers = np.rint((time_ms / 1000.0) * fps).astype(np.int64)
        lo = np.clip(centers - rad, 0, t_song - 1)
        hi = np.clip(centers + rad + 1, 1, t_song)
        counts = np.maximum(1, hi - lo).astype(np.float32)[:, None]
        lo_t = torch.from_numpy(lo)
        hi_t = torch.from_numpy(hi)
        pooled = (csum[hi_t] - csum[lo_t]).numpy() / counts
        return pooled.astype(np.float16), True
    except Exception:
        return np.zeros((n, SONG_STEM_DIM), dtype=np.float16), False


def _parse_single_row(job: dict[str, Any]) -> dict[str, Any] | None:
    pm = extract_placement_beatmap(
        job["bm_path"],
        target_sr=job["sr"],
        aim_sr=job["aim_sr"],
        speed_sr=job["speed_sr"],
        year=job["year"],
        beatmap_id=job["beatmap_id"],
        beatmap_set_id=job["beatmap_set_id"],
        audio_path=job["audio_path"],
        beatmap_path=job["bm_path"],
    )
    if pm is None or pm.n_objects < job["min_objects"]:
        return None
    record = {
        "obj_type": pm.obj_type.astype(np.uint8),
        "obj_cond": pm.obj_cond.astype(np.float16),
        "target": pm.target.astype(np.float32),
        "time_ms": pm.time_ms.astype(np.float32),
        "end_time_ms": pm.end_time_ms.astype(np.float32),
        "beat_pos": pm.beat_pos.astype(np.float32),
        "pixel_length": pm.pixel_length.astype(np.float32),
        "repeats": pm.repeats.astype(np.int16),
        "new_combo": pm.new_combo.astype(np.uint8),
        "dt_prev_tail_ms": pm.dt_prev_tail_ms.astype(np.float32),
        "global_cond": pm.global_cond.astype(np.float32),
        "circle_size": float(pm.circle_size),
        "target_sr": float(pm.target_sr),
        "aim_sr": float(pm.aim_sr),
        "speed_sr": float(pm.speed_sr),
        "slider_multiplier": float(pm.slider_multiplier),
        "beatmap_id": int(pm.beatmap_id),
        "beatmap_set_id": int(pm.beatmap_set_id),
        "user_id": int(job.get("user_id", 0)),
        "mapper_id": int(hash_mapper_id(job.get("user_id", 0), MAPPER_VOCAB_SIZE)),
        "tag_vec": job.get("tag_vec", np.zeros((TAG_DIM,), dtype=np.float32)).astype(np.float16),
        "audio_path": pm.audio_path,
        "beatmap_path": pm.beatmap_path,
    }
    if job["feature_dir"]:
        stems, has_audio = pool_song_stems_for_objects(pm.audio_path, pm.time_ms, job["feature_dir"])
        record["audio_stems"] = stems
        record["has_audio"] = bool(has_audio)
    return record


def load_lazer_records(
    lazer_or_index: str | Path,
    *,
    ranked_statuses: Sequence[int] = (1, 2, 3, 4),
    min_objects: int = 24,
    min_sr: float = 1.0,
    max_sr: float = 12.0,
    feature_dir: str | Path | None = None,
    cache_path: str | Path | None = None,
    num_workers: int = 8,
    refresh_cache: bool = False,
) -> list[dict[str, Any]]:
    """Parse (or load cached) full-song PlacementBeatmap records from a local osu!lazer library."""
    index_dir = resolve_lazer_index_dir(lazer_or_index)
    meta_path = index_dir / "metadata.parquet"

    if cache_path is None:
        key_src = (
            f"v3:{meta_path}:{meta_path.stat().st_mtime_ns}:"
            f"{tuple(sorted(ranked_statuses))}:{min_objects}:{min_sr}:{max_sr}:{feature_dir or ''}"
        )
        key = hashlib.sha256(key_src.encode()).hexdigest()[:16]
        cache_path = Path.home() / ".cache" / "mapperatorinator" / "placement" / f"lazer_{key}.pt"
    else:
        cache_path = Path(cache_path)

    if cache_path.is_file() and not refresh_cache:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    tags_by_set = load_beatmapset_tags_map()
    zero_tags = np.zeros((TAG_DIM,), dtype=np.float32)

    df = pd.read_parquet(meta_path)
    if "ModeInt" in df.columns:
        df = df[df["ModeInt"] == 0]
    if ranked_statuses:
        df = df[df["Ranked"].isin(list(ranked_statuses))]
    if "DifficultyRating" in df.columns:
        df = df[(df["DifficultyRating"] >= min_sr) & (df["DifficultyRating"] <= max_sr)]

    jobs: list[dict[str, Any]] = []
    for row in df.itertuples():
        folder = str(getattr(row, "BeatmapSetFolder", "") or "")
        bm_file = str(getattr(row, "BeatmapFile", "") or "")
        au_file = str(getattr(row, "AudioFile", "") or "")
        bm_path = index_dir / "data" / folder / bm_file if folder else Path(bm_file)
        au_path = index_dir / "data" / folder / au_file if (folder and au_file) else Path(au_file) if au_file else Path("")
        if not bm_path.is_file():
            continue
        sub = getattr(row, "SubmittedDate", None)
        year = 2022.0
        if sub is not None and pd.notna(sub):
            try:
                year = float(pd.Timestamp(sub).year)
            except Exception:
                year = 2022.0
        sr = float(getattr(row, "DifficultyRating", 5.0) or 5.0)
        aim_sr = float(getattr(row, "AimRating", 0.0) or 0.0)
        speed_sr = float(getattr(row, "SpeedRating", 0.0) or 0.0)
        bm_id = int(getattr(row, "Id", 0) or 0)
        bm_set_id = int(getattr(row, "BeatmapSetId", 0) or 0)
        uid = int(getattr(row, "UserId", 0) or 0)
        tag_vec = tags_by_set.get(bm_id)
        if tag_vec is None:
            tag_vec = tags_by_set.get(bm_set_id, zero_tags)
        jobs.append(
            {
                "bm_path": str(bm_path),
                "audio_path": str(au_path) if au_path.is_file() else "",
                "sr": sr if math.isfinite(sr) else 5.0,
                "aim_sr": aim_sr if math.isfinite(aim_sr) else 0.0,
                "speed_sr": speed_sr if math.isfinite(speed_sr) else 0.0,
                "year": year,
                "beatmap_id": bm_id,
                "beatmap_set_id": bm_set_id,
                "user_id": uid,
                "tag_vec": tag_vec,
                "min_objects": int(min_objects),
                "feature_dir": str(feature_dir) if feature_dir else "",
            }
        )

    records: list[dict[str, Any]] = []
    workers = max(1, min(int(num_workers), len(jobs) or 1))
    if workers == 1:
        for job in jobs:
            rec = _parse_single_row(job)
            if rec is not None:
                records.append(rec)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rec in pool.map(_parse_single_row, jobs, chunksize=16):
                if rec is not None:
                    records.append(rec)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.pt")
    torch.save(records, tmp_path)
    tmp_path.replace(cache_path)
    return records


def split_records_by_song(
    records: Sequence[dict[str, Any]],
    *,
    val_fraction: float = 0.08,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic song-level train/val split by BeatmapSetId (zero song leakage)."""
    set_ids = sorted({int(r["beatmap_set_id"]) for r in records})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(set_ids))
    n_val = max(1, int(round(len(set_ids) * float(val_fraction))))
    val_sets = {set_ids[i] for i in perm[:n_val]}
    train_recs = [r for r in records if int(r["beatmap_set_id"]) not in val_sets]
    val_recs = [r for r in records if int(r["beatmap_set_id"]) in val_sets]
    return train_recs, val_recs


class PlacementDataset(Dataset):
    """PyTorch Dataset over full-song (or cropped marathon) PlacementBeatmap records."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        *,
        max_seq_len: int = 2048,
        augment: bool = True,
        drop_aim_speed_prob: float = 0.25,
        drop_audio_prob: float = 0.25,
        use_audio: bool = False,
    ):
        self.records = list(records)
        self.max_seq_len = int(max_seq_len)
        self.augment = bool(augment)
        self.drop_aim_speed_prob = float(drop_aim_speed_prob)
        self.drop_audio_prob = float(drop_audio_prob)
        self.use_audio = bool(use_audio)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        n = len(rec["obj_type"])
        if n > self.max_seq_len:
            if self.augment:
                start = int(np.random.randint(0, n - self.max_seq_len + 1))
            else:
                start = 0
            end = start + self.max_seq_len
        else:
            start, end = 0, n

        obj_type = torch.from_numpy(rec["obj_type"][start:end].astype(np.int64))
        obj_cond = torch.from_numpy(rec["obj_cond"][start:end].astype(np.float32))
        target = torch.from_numpy(rec["target"][start:end].astype(np.float32))
        beat_pos = torch.from_numpy(rec["beat_pos"][start:end].astype(np.float32))
        pixel_length = torch.from_numpy(rec["pixel_length"][start:end].astype(np.float32))
        repeats = torch.from_numpy(rec["repeats"][start:end].astype(np.int64))
        dt_prev_tail = torch.from_numpy(rec["dt_prev_tail_ms"][start:end].astype(np.float32))
        global_cond = torch.from_numpy(rec["global_cond"].astype(np.float32).copy())

        if self.augment:
            flip_h = bool(np.random.random() < 0.5)
            flip_v = bool(np.random.random() < 0.5)
            target = apply_flip_augmentation(target, flip_h, flip_v)
            # Randomly mask aim_sr / speed_sr so inference works cleanly when only target_sr is provided
            if np.random.random() < self.drop_aim_speed_prob:
                global_cond[1] = 0.0
                global_cond[2] = 0.0
                global_cond[8] = 0.0

        item = {
            "obj_type": obj_type,
            "obj_cond": obj_cond,
            "target": target,
            "beat_pos": beat_pos - beat_pos[0],  # relative beat coordinate within slice
            "pixel_length": pixel_length,
            "is_slider": (obj_type == OBJ_SLIDER).float(),
            "is_spinner": (obj_type == OBJ_SPINNER).float(),
            "is_odd_repeat": ((obj_type == OBJ_SLIDER) & ((repeats % 2) == 1)).float(),
            "dt_prev_tail": dt_prev_tail,
            "global_cond": global_cond,
            "mapper_id": torch.tensor(int(rec.get("mapper_id", 0)), dtype=torch.long),
            "tag_vec": torch.from_numpy(
                np.asarray(rec.get("tag_vec", np.zeros((TAG_DIM,), dtype=np.float32)), dtype=np.float32)
            ),
            "target_sr": torch.tensor(float(rec["target_sr"]), dtype=torch.float32),
            "circle_size": torch.tensor(float(rec["circle_size"]), dtype=torch.float32),
        }

        if self.use_audio:
            if "audio_stems" in rec and rec.get("has_audio", False):
                stems = torch.from_numpy(rec["audio_stems"][start:end].astype(np.float32))
                if self.augment and np.random.random() < self.drop_audio_prob:
                    stems.zero_()
            else:
                stems = torch.zeros((end - start, SONG_STEM_DIM), dtype=torch.float32)
            item["audio_stems"] = stems

        return item


def collate_placement_batch(batch: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad variable-length full-song placement sequences to a Tensor-Core-friendly multiple of 8."""
    bsz = len(batch)
    max_n = max(x["obj_type"].shape[0] for x in batch)
    pad_n = ((max_n + 7) // 8) * 8

    obj_type = torch.zeros((bsz, pad_n), dtype=torch.long)
    obj_cond = torch.zeros((bsz, pad_n, OBJ_COND_DIM), dtype=torch.float32)
    target = torch.zeros((bsz, pad_n, TARGET_DIM), dtype=torch.float32)
    beat_pos = torch.zeros((bsz, pad_n), dtype=torch.float32)
    pixel_length = torch.zeros((bsz, pad_n), dtype=torch.float32)
    is_slider = torch.zeros((bsz, pad_n), dtype=torch.float32)
    is_spinner = torch.zeros((bsz, pad_n), dtype=torch.float32)
    is_odd_repeat = torch.zeros((bsz, pad_n), dtype=torch.float32)
    dt_prev_tail = torch.full((bsz, pad_n), 1000.0, dtype=torch.float32)
    mask = torch.zeros((bsz, pad_n), dtype=torch.bool)
    lengths = torch.zeros((bsz,), dtype=torch.long)

    has_audio = "audio_stems" in batch[0]
    audio_stems = torch.zeros((bsz, pad_n, SONG_STEM_DIM), dtype=torch.float32) if has_audio else None

    for i, item in enumerate(batch):
        n = item["obj_type"].shape[0]
        lengths[i] = n
        mask[i, :n] = True
        obj_type[i, :n] = item["obj_type"]
        obj_cond[i, :n] = item["obj_cond"]
        target[i, :n] = item["target"]
        beat_pos[i, :n] = item["beat_pos"]
        pixel_length[i, :n] = item["pixel_length"]
        is_slider[i, :n] = item["is_slider"]
        is_spinner[i, :n] = item["is_spinner"]
        is_odd_repeat[i, :n] = item["is_odd_repeat"]
        dt_prev_tail[i, :n] = item["dt_prev_tail"]
        if audio_stems is not None:
            audio_stems[i, :n] = item["audio_stems"]

    out = {
        "obj_type": obj_type,
        "obj_cond": obj_cond,
        "target": target,
        "beat_pos": beat_pos,
        "pixel_length": pixel_length,
        "is_slider": is_slider,
        "is_spinner": is_spinner,
        "is_odd_repeat": is_odd_repeat,
        "dt_prev_tail": dt_prev_tail,
        "mask": mask,
        "lengths": lengths,
        "global_cond": torch.stack([x["global_cond"] for x in batch], dim=0),
        "mapper_id": torch.stack([x["mapper_id"] for x in batch], dim=0),
        "tag_vec": torch.stack([x["tag_vec"] for x in batch], dim=0),
        "target_sr": torch.stack([x["target_sr"] for x in batch], dim=0),
        "circle_size": torch.stack([x["circle_size"] for x in batch], dim=0),
    }
    if audio_stems is not None:
        out["audio_stems"] = audio_stems
    return out
