"""Song-cached osu!lazer beat-grid dataset and fixed-shape GPU packer for Stage 1 Rhythm Conformer."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
from safetensors.torch import load_file, save_file
import torch
from torch.utils.data import Dataset

from mapperatorinator.conditioning.auxiliary import SOURCES, VERSION, _file_digest, atomic_write
from mapperatorinator.placement.data import SONG_STEM_DIM, resolve_lazer_index_dir
from mapperatorinator.placement.packed import build_doc_block_mask
from mapperatorinator.placement.schema import GLOBAL_COND_DIM
from mapperatorinator.placement.styles import (
    MAPPER_VOCAB_SIZE,
    TAG_DIM,
    hash_mapper_id,
    load_beatmapset_tags_map,
)
from mapperatorinator.rhythm.audio_spec import (
    AUDIO_SPEC_DIM,
    SPEC_INT8_SCALE,
    dequantize_spec_int8,
    extract_stereo_hpss_spec,
    sample_spec_3tap_int8,
)
from mapperatorinator.rhythm.grid import (
    GRID_COND_DIM,
    extract_beat_grid_map,
)

SONG_TOPLINE_DIM = SOURCES["song_topline"][2]  # 768
_CONV_SEP_GAP = 8  # Masked-zero separator slots between packed songs (> conv radius 7)


class SongFeatureStore:
    """Shared song-level cache of 100 Hz stereo BS-RoFormer `song_stems` (260d) & optional `song_topline` (768d).

    Stores one tensor per unique song (491 songs = ~3.0 GB stems, ~8.8 GB topline) instead of
    duplicating across beatmap difficulties, and pools onto any beat-grid in <1 ms via 3-tap filtering.
    """

    def __init__(
        self,
        feature_dir: str | Path | None,
        *,
        use_spec: bool = False,
        use_stems: bool = True,
        use_topline: bool = False,
        preload_digests: Sequence[str] | None = None,
        preload_audio_paths: dict[str, str] | None = None,
        spec_workers: int = 6,
        max_cache_items: int = 600,
    ):
        self.feature_dir = Path(feature_dir) if feature_dir else None
        self.use_spec = bool(use_spec and self.feature_dir is not None)
        self.use_stems = bool(use_stems and self.feature_dir is not None)
        self.use_topline = bool(use_topline and self.feature_dir is not None)
        self.max_cache_items = int(max_cache_items)
        self._spec_cache: OrderedDict[str, tuple[torch.Tensor, float] | None] = OrderedDict()
        self._stems_cache: OrderedDict[str, tuple[torch.Tensor, float] | None] = OrderedDict()
        self._topline_cache: OrderedDict[str, tuple[torch.Tensor, float] | None] = OrderedDict()

        if self.use_spec and preload_audio_paths:
            self.ensure_spec_cached(preload_audio_paths, num_workers=spec_workers)

        if preload_digests:
            unique = sorted({d for d in preload_digests if d})
            for dig in unique:
                if self.use_spec:
                    self._get_spec_track(dig)
                if self.use_stems:
                    self._get_track("song_stems", dig, self._stems_cache)
                if self.use_topline:
                    self._get_track("song_topline", dig, self._topline_cache)

    def _spec_path(self, digest: str) -> Path:
        assert self.feature_dir is not None
        return self.feature_dir / "v1-song_spec-hpss128" / f"{digest}.safetensors"

    def ensure_spec_cached(self, digest_to_audio: dict[str, str], *, num_workers: int = 6) -> int:
        """Ensure 128-dim stereo HPSS-Mel+Flux `.safetensors` exist for all `(digest -> audio_path)` pairs."""
        if not self.use_spec or self.feature_dir is None:
            return 0
        missing: list[tuple[str, str, str]] = []
        for dig, ap in digest_to_audio.items():
            if not dig or not ap:
                continue
            p = self._spec_path(dig)
            if not p.is_file() and Path(ap).is_file():
                missing.append((dig, ap, str(p)))
        if not missing:
            return 0

        def _extract_one(item: tuple[str, str, str]) -> bool:
            _dig, ap, out_s = item
            try:
                spec_i8, dur_ms = extract_stereo_hpss_spec(ap, device="cpu", quantize_int8=True)
                tensors = {
                    "features": spec_i8.contiguous(),
                    "duration_ms": torch.tensor([float(dur_ms)], dtype=torch.float64),
                }
                atomic_write(Path(out_s), lambda tmp, _t=tensors: save_file(_t, tmp))
                return True
            except Exception:
                return False

        n_ok = 0
        workers = max(1, min(int(num_workers), len(missing)))
        if workers == 1:
            for item in missing:
                n_ok += int(_extract_one(item))
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for ok in pool.map(_extract_one, missing):
                    n_ok += int(ok)
        return n_ok

    def _get_spec_track(self, digest: str, audio_path: str = "") -> tuple[torch.Tensor, float] | None:
        if not digest or self.feature_dir is None:
            return None
        if digest in self._spec_cache:
            self._spec_cache.move_to_end(digest)
            return self._spec_cache[digest]
        path = self._spec_path(digest)
        if not path.is_file() and audio_path and Path(audio_path).is_file():
            self.ensure_spec_cached({digest: audio_path}, num_workers=1)
        val: tuple[torch.Tensor, float] | None = None
        if path.is_file():
            try:
                data = load_file(str(path))
                feat = data["features"].to(torch.int8).contiguous()
                dur_ms = float(data["duration_ms"].item())
                if feat.ndim == 2 and feat.shape[0] >= 2 and feat.shape[1] == AUDIO_SPEC_DIM and dur_ms > 0.0:
                    val = (feat, dur_ms)
            except Exception:
                val = None
        self._spec_cache[digest] = val
        while len(self._spec_cache) > self.max_cache_items:
            self._spec_cache.popitem(last=False)
        return val

    def sample_spec(self, digest: str, slot_time_ms: np.ndarray, *, audio_path: str = "") -> torch.Tensor | None:
        if not self.use_spec:
            return None
        entry = self._get_spec_track(digest, audio_path=audio_path)
        if entry is None:
            return torch.zeros((len(slot_time_ms), AUDIO_SPEC_DIM), dtype=torch.bfloat16)
        q = sample_spec_3tap_int8(entry[0], entry[1], slot_time_ms)
        return dequantize_spec_int8(torch.from_numpy(q), dtype=torch.bfloat16)

    def _track_path(self, name: str, digest: str) -> Path:
        assert self.feature_dir is not None
        return self.feature_dir / f"v{VERSION}-{name}-{SOURCES[name][1]}" / f"{digest}.safetensors"

    def _get_track(
        self,
        name: str,
        digest: str,
        cache: OrderedDict[str, tuple[torch.Tensor, float] | None],
    ) -> tuple[torch.Tensor, float] | None:
        if not digest or self.feature_dir is None:
            return None
        if digest in cache:
            cache.move_to_end(digest)
            return cache[digest]
        path = self._track_path(name, digest)
        val: tuple[torch.Tensor, float] | None = None
        if path.is_file():
            try:
                data = load_file(str(path))
                feat = data["features"].to(torch.bfloat16).contiguous()
                dur_ms = float(data["duration_ms"].item())
                if feat.ndim == 2 and feat.shape[0] >= 2 and dur_ms > 0.0:
                    val = (feat, dur_ms)
            except Exception:
                val = None
        cache[digest] = val
        while len(cache) > self.max_cache_items:
            cache.popitem(last=False)
        return val

    @staticmethod
    def _sample_3tap(track: torch.Tensor, duration_ms: float, slot_time_ms: np.ndarray) -> torch.Tensor:
        """Sample (T_slots, D) using sharp 3-tap (±10 ms) weighted kernel [0.25, 0.5, 0.25]."""
        t_song = track.shape[0]
        fps = t_song / (duration_ms / 1000.0)
        centers = np.rint((slot_time_ms / 1000.0) * fps).astype(np.int64)
        c0 = torch.from_numpy(np.clip(centers, 0, t_song - 1))
        cm = torch.from_numpy(np.clip(centers - 1, 0, t_song - 1))
        cp = torch.from_numpy(np.clip(centers + 1, 0, t_song - 1))
        out = 0.5 * track[c0].float() + 0.25 * track[cm].float() + 0.25 * track[cp].float()
        return out.to(torch.bfloat16)

    def sample_features(
        self,
        digest: str,
        slot_time_ms: np.ndarray,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        n = len(slot_time_ms)
        stems_out: torch.Tensor | None = None
        topline_out: torch.Tensor | None = None

        if self.use_stems:
            entry = self._get_track("song_stems", digest, self._stems_cache)
            if entry is not None:
                stems_out = self._sample_3tap(entry[0], entry[1], slot_time_ms)
            else:
                stems_out = torch.zeros((n, SONG_STEM_DIM), dtype=torch.bfloat16)

        if self.use_topline:
            entry = self._get_track("song_topline", digest, self._topline_cache)
            if entry is not None:
                topline_out = self._sample_3tap(entry[0], entry[1], slot_time_ms)
            else:
                topline_out = torch.zeros((n, SONG_TOPLINE_DIM), dtype=torch.bfloat16)

        return stems_out, topline_out


def _parse_rhythm_row(job: dict[str, Any]) -> dict[str, Any] | None:
    gm = extract_beat_grid_map(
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
    if gm is None or gm.n_slots < job["min_slots"]:
        return None
    return {
        "slot_time_ms": gm.slot_time_ms.astype(np.float32),
        "beat_pos": gm.beat_pos.astype(np.float32),
        "subdiv": gm.subdiv.astype(np.uint8),
        "grid_cond": gm.grid_cond.astype(np.float16),
        "tokens": gm.tokens.astype(np.uint8),
        "new_combo": gm.new_combo.astype(np.uint8),
        "sv_log": gm.sv_log.astype(np.float16),
        "redlines": gm.redlines,
        "global_cond": gm.global_cond.astype(np.float32),
        "circle_size": float(gm.circle_size),
        "approach_rate": float(gm.approach_rate),
        "overall_difficulty": float(gm.overall_difficulty),
        "hp_drain_rate": float(gm.hp_drain_rate),
        "slider_multiplier": float(gm.slider_multiplier),
        "target_sr": float(gm.target_sr),
        "aim_sr": float(gm.aim_sr),
        "speed_sr": float(gm.speed_sr),
        "beatmap_id": int(gm.beatmap_id),
        "beatmap_set_id": int(gm.beatmap_set_id),
        "user_id": int(job["user_id"]),
        "mapper_id": int(hash_mapper_id(job["user_id"], MAPPER_VOCAB_SIZE)),
        "tag_vec": job["tag_vec"].astype(np.float16),
        "audio_digest": str(job["audio_digest"]),
        "audio_path": gm.audio_path,
        "beatmap_path": gm.beatmap_path,
    }


def load_lazer_rhythm_records(
    lazer_or_index: str | Path,
    *,
    ranked_statuses: Sequence[int] = (1, 2, 3, 4),
    min_slots: int = 128,
    min_sr: float = 1.0,
    max_sr: float = 12.0,
    cache_path: str | Path | None = None,
    num_workers: int = 8,
    refresh_cache: bool = False,
) -> list[dict[str, Any]]:
    """Parse (or load cached) full-song BeatGridMap records from local osu!lazer library."""
    index_dir = resolve_lazer_index_dir(lazer_or_index)
    meta_path = index_dir / "metadata.parquet"

    if cache_path is None:
        key_src = (
            f"rhythm_v2_snap24:{meta_path}:{meta_path.stat().st_mtime_ns}:"
            f"{tuple(sorted(ranked_statuses))}:{min_slots}:{min_sr}:{max_sr}"
        )
        key = hashlib.sha256(key_src.encode()).hexdigest()[:16]
        cache_path = Path.home() / ".cache" / "mapperatorinator" / "rhythm" / f"lazer_{key}.pt"
    else:
        cache_path = Path(cache_path)

    if cache_path.is_file() and not refresh_cache:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    tags_map = load_beatmapset_tags_map()
    zero_tags = np.zeros((TAG_DIM,), dtype=np.float32)

    df = pd.read_parquet(meta_path)
    if "ModeInt" in df.columns:
        df = df[df["ModeInt"] == 0]
    if ranked_statuses:
        df = df[df["Ranked"].isin(list(ranked_statuses))]
    if "DifficultyRating" in df.columns:
        df = df[(df["DifficultyRating"] >= min_sr) & (df["DifficultyRating"] <= max_sr)]

    # Hash each unique audio file once
    digest_cache: dict[str, str] = {}
    jobs: list[dict[str, Any]] = []
    for row in df.itertuples():
        folder = str(getattr(row, "BeatmapSetFolder", "") or "")
        bm_file = str(getattr(row, "BeatmapFile", "") or "")
        au_file = str(getattr(row, "AudioFile", "") or "")
        bm_path = index_dir / "data" / folder / bm_file if folder else Path(bm_file)
        au_path = index_dir / "data" / folder / au_file if (folder and au_file) else Path(au_file) if au_file else Path("")
        if not bm_path.is_file():
            continue
        au_str = str(au_path) if au_path.is_file() else ""
        if au_str:
            if au_str not in digest_cache:
                digest_cache[au_str] = _file_digest(au_str, 1.0)
            au_dig = digest_cache[au_str]
        else:
            au_dig = ""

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
        tv = tags_map.get(bm_id)
        if tv is None:
            tv = tags_map.get(bm_set_id, zero_tags)
        jobs.append(
            {
                "bm_path": str(bm_path),
                "audio_path": au_str,
                "audio_digest": au_dig,
                "sr": sr if math.isfinite(sr) else 5.0,
                "aim_sr": aim_sr if math.isfinite(aim_sr) else 0.0,
                "speed_sr": speed_sr if math.isfinite(speed_sr) else 0.0,
                "year": year,
                "beatmap_id": bm_id,
                "beatmap_set_id": bm_set_id,
                "user_id": uid,
                "tag_vec": tv,
                "min_slots": int(min_slots),
            }
        )

    records: list[dict[str, Any]] = []
    workers = max(1, min(int(num_workers), len(jobs) or 1))
    if workers == 1:
        for job in jobs:
            rec = _parse_rhythm_row(job)
            if rec is not None:
                records.append(rec)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rec in pool.map(_parse_rhythm_row, jobs, chunksize=16):
                if rec is not None:
                    records.append(rec)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.pt")
    torch.save(records, tmp)
    tmp.replace(cache_path)
    return records


class PackedRhythmBatcher:
    """Packs full-song 1/12-beat grids into fixed `(1, T_pack)` GPU microbatches with conv-safe gaps."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        feature_store: SongFeatureStore | None = None,
        *,
        song_spec_map: dict[str, tuple[torch.Tensor, float]] | None = None,
        use_spec: bool = False,
        pack_tokens: int = 16384,
        max_slots: int = 8192,
        max_docs_per_pack: int = 16,
        augment: bool = True,
        drop_aim_speed_prob: float = 0.30,
        drop_stems_prob: float = 0.0,
        drop_topline_prob: float = 0.20,
        device: torch.device | str = "cuda",
    ):
        self.records = list(records)
        self.store = feature_store
        self.song_spec_map = song_spec_map
        self.use_spec = bool(use_spec or song_spec_map is not None or (feature_store is not None and feature_store.use_spec))
        self.use_stems = bool(feature_store is not None and feature_store.use_stems)
        self.use_topline = bool(feature_store is not None and feature_store.use_topline)
        self.pack_tokens = int(((pack_tokens + 127) // 128) * 128)
        self.max_slots = int(min(max_slots, self.pack_tokens))
        self.max_docs_per_pack = int(max_docs_per_pack)
        self.augment = bool(augment)
        self.drop_aim_speed_prob = float(drop_aim_speed_prob)
        self.drop_stems_prob = float(drop_stems_prob)
        self.drop_topline_prob = float(drop_topline_prob)
        self.device = torch.device(device)

        self.n_maps = len(self.records)
        self.lengths = np.array([min(len(r["tokens"]), self.max_slots) for r in self.records], dtype=np.int32)
        self.raw_lengths = np.array([len(r["tokens"]) for r in self.records], dtype=np.int32)

    def _plan_packs(self, rng: np.random.Generator) -> list[list[int]]:
        order = rng.permutation(self.n_maps) if self.augment else np.arange(self.n_maps)
        if self.augment:
            noisy = self.lengths[order].astype(np.float32) + rng.uniform(-256.0, 256.0, size=self.n_maps)
            order = order[np.argsort(-noisy)]
        else:
            order = order[np.argsort(-self.lengths[order])]

        packs: list[list[int]] = []
        rem: list[int] = []
        for idx in order:
            L = int(self.lengths[idx]) + _CONV_SEP_GAP
            placed = False
            for p_i in range(len(packs)):
                if rem[p_i] >= L and len(packs[p_i]) < self.max_docs_per_pack - 1:
                    packs[p_i].append(int(idx))
                    rem[p_i] -= L
                    placed = True
                    break
            if not placed:
                packs.append([int(idx)])
                rem.append(max(0, self.pack_tokens - L))

        if self.augment:
            perm = rng.permutation(len(packs))
            packs = [packs[int(i)] for i in perm]
        return packs

    def num_packs_approx(self) -> int:
        return max(1, int(np.ceil(float((self.lengths + _CONV_SEP_GAP).sum()) / float(self.pack_tokens))))

    def iter_batches(self, *, seed: int = 0, use_flex_mask: bool = True) -> Iterator[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        packs = self._plan_packs(rng)
        T = self.pack_tokens
        M_max = self.max_docs_per_pack
        dev = self.device
        pin = dev.type == "cuda"

        for pack in packs:
            tokens = torch.zeros((1, T), dtype=torch.long)
            new_combo = torch.zeros((1, T), dtype=torch.float32)
            sv_log = torch.zeros((1, T), dtype=torch.float32)
            subdiv = torch.zeros((1, T), dtype=torch.long)
            grid_cond = torch.zeros((1, T, GRID_COND_DIM), dtype=torch.float16)
            beat_pos = torch.zeros((1, T), dtype=torch.float32)
            pos_idx = torch.zeros((1, T), dtype=torch.long)
            mask = torch.zeros((1, T), dtype=torch.bool)
            pad_doc = M_max - 1
            doc_id = torch.full((1, T), pad_doc, dtype=torch.long)

            spec = torch.zeros((1, T, AUDIO_SPEC_DIM), dtype=torch.bfloat16) if self.use_spec else None
            stems = torch.zeros((1, T, SONG_STEM_DIM), dtype=torch.bfloat16) if self.use_stems else None
            topline = torch.zeros((1, T, SONG_TOPLINE_DIM), dtype=torch.bfloat16) if self.use_topline else None

            global_cond = torch.zeros((M_max, GLOBAL_COND_DIM), dtype=torch.float32)
            mapper_id = torch.zeros((M_max,), dtype=torch.long)
            tag_vec = torch.zeros((M_max, TAG_DIM), dtype=torch.float32)

            cursor = 0
            n_real_tokens = 0
            n_docs = min(len(pack), M_max - 1)
            for d_i in range(n_docs):
                rec = self.records[pack[d_i]]
                raw_n = len(rec["tokens"])
                L = min(raw_n, self.max_slots)
                if cursor + L > T:
                    break
                if raw_n > L:
                    start = int(rng.integers(0, raw_n - L + 1)) if self.augment else 0
                else:
                    start = 0
                end = start + L
                sl = slice(cursor, cursor + L)

                slot_t = rec["slot_time_ms"][start:end]
                bp = rec["beat_pos"][start:end]
                tokens[0, sl] = torch.from_numpy(rec["tokens"][start:end].astype(np.int64))
                new_combo[0, sl] = torch.from_numpy(rec["new_combo"][start:end].astype(np.float32))
                sv_log[0, sl] = torch.from_numpy(rec["sv_log"][start:end].astype(np.float32))
                subdiv[0, sl] = torch.from_numpy(rec["subdiv"][start:end].astype(np.int64))
                grid_cond[0, sl] = torch.from_numpy(rec["grid_cond"][start:end].astype(np.float16))
                beat_pos[0, sl] = torch.from_numpy((bp - bp[0]).astype(np.float32))
                pos_idx[0, sl] = torch.arange(L, dtype=torch.long)
                mask[0, sl] = True
                doc_id[0, sl] = d_i

                if spec is not None:
                    pre_spec = rec.get("audio_spec")
                    if pre_spec is not None:
                        spec_slice = torch.from_numpy(pre_spec[start:end])
                        spec[0, sl] = dequantize_spec_int8(spec_slice, dtype=torch.bfloat16)
                    elif self.song_spec_map is not None and rec.get("song_key") in self.song_spec_map:
                        song_tensor, song_dur = self.song_spec_map[rec["song_key"]]
                        q_np = sample_spec_3tap_int8(song_tensor, song_dur, slot_t)
                        spec[0, sl] = dequantize_spec_int8(torch.from_numpy(q_np), dtype=torch.bfloat16)
                    elif self.store is not None:
                        sp_feat = self.store.sample_spec(rec.get("audio_digest", ""), slot_t, audio_path=rec.get("audio_path", ""))
                        if sp_feat is not None:
                            spec[0, sl] = sp_feat

                if self.store is not None and (stems is not None or topline is not None):
                    s_feat, top_feat = self.store.sample_features(rec.get("audio_digest", ""), slot_t)
                    if stems is not None and s_feat is not None:
                        if not (self.augment and self.drop_stems_prob > 0.0 and rng.random() < self.drop_stems_prob):
                            stems[0, sl] = s_feat
                    if topline is not None and top_feat is not None:
                        if not (self.augment and rng.random() < self.drop_topline_prob):
                            topline[0, sl] = top_feat

                gc = torch.from_numpy(rec["global_cond"].astype(np.float32).copy())
                if self.augment and rng.random() < self.drop_aim_speed_prob:
                    gc[1] = 0.0
                    gc[2] = 0.0
                    gc[8] = 0.0
                global_cond[d_i] = gc
                mapper_id[d_i] = int(rec.get("mapper_id", 0))
                tag_vec[d_i] = torch.from_numpy(
                    np.asarray(rec.get("tag_vec", np.zeros((TAG_DIM,), dtype=np.float32)), dtype=np.float32)
                )

                n_real_tokens += L
                cursor += L + _CONV_SEP_GAP

            def _to_dev(x: torch.Tensor) -> torch.Tensor:
                if pin:
                    x = x.pin_memory()
                return x.to(dev, non_blocking=pin)

            doc_id_g = _to_dev(doc_id)
            mask_g = _to_dev(mask)
            batch: dict[str, Any] = {
                "tokens": _to_dev(tokens),
                "new_combo": _to_dev(new_combo),
                "sv_log": _to_dev(sv_log),
                "subdiv": _to_dev(subdiv),
                "grid_cond": _to_dev(grid_cond).float(),
                "beat_pos": _to_dev(beat_pos),
                "pos_idx": _to_dev(pos_idx),
                "mask": mask_g,
                "doc_id": doc_id_g,
                "global_cond": _to_dev(global_cond),
                "mapper_id": _to_dev(mapper_id),
                "tag_vec": _to_dev(tag_vec),
                "n_real_tokens": n_real_tokens,
                "n_real_songs": n_docs,
            }
            if spec is not None:
                batch["audio_spec"] = _to_dev(spec)
            if stems is not None:
                batch["audio_stems"] = _to_dev(stems)
            if topline is not None:
                batch["audio_topline"] = _to_dev(topline)
            if use_flex_mask and dev.type == "cuda":
                batch["block_mask"] = build_doc_block_mask(doc_id_g, mask_g)
            yield batch
