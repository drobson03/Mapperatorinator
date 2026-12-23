"""Streaming `project-riz/osu-beatmaps` (`original/` stereo subset) parser & pretrainer for Stage 1 Rhythm Conformer.

Streams `original/data-XXXXXX.tar` shards over HTTP in parallel processes, parses modern ranked
osu!standard beatmaps onto their canonical 1/12-beat grid, extracts 100 Hz 128-dim stereo
HPSS-Mel + Onset Flux features directly from the interleaved stereo audio member (skipping audio
bytes for filtered-out beatmapsets), and caches resumable `.pt` shards (~200 MB/shard).

Pretrains `RhythmConformer` (`spec_dim=128`, packed `flex_attention` + `torch.compile` + Muon)
while evaluating live on the held-out local osu!lazer validation split. The resulting checkpoint
transfers cleanly into `mapperatorinator.rhythm.train --init-ckpt ... --use-spec --use-stems --use-topline`
with zero-initialized BS-RoFormer `song_stems` & MuScriptor `song_topline` residual adapters.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import math
from pathlib import Path
import tarfile
import time
from typing import Any, Sequence

from huggingface_hub import hf_hub_url, list_repo_files
import numpy as np
import requests
from slider import Beatmap
import torch

from mapperatorinator.beatmap.metrics import compute_beatmap_metrics
from mapperatorinator.dataset.metadata import get_web_submitted_date
from mapperatorinator.placement.data import split_records_by_song
from mapperatorinator.placement.model import ensure_triton_libcuda_env
from mapperatorinator.placement.styles import (
    MAPPER_VOCAB_SIZE,
    TAG_DIM,
    hash_mapper_id,
    load_beatmapset_tags_map,
)
from mapperatorinator.rhythm.audio_spec import (
    AUDIO_SPEC_DIM,
    extract_stereo_hpss_spec,
)
from mapperatorinator.rhythm.data import (
    PackedRhythmBatcher,
    SongFeatureStore,
    load_lazer_rhythm_records,
)
from mapperatorinator.rhythm.grid import extract_beat_grid_map
from mapperatorinator.rhythm.loss import RhythmLossWeights, compute_rhythm_loss
from mapperatorinator.rhythm.model import RhythmConformer, RhythmConformerConfig
from mapperatorinator.rhythm.train import (
    _update_ema,
    build_rhythm_optimizer,
    evaluate_rhythm_generation,
    evaluate_rhythm_val,
    save_rhythm_checkpoint,
)

_AUDIO_EXTS = (".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus")


def _parse_web_rhythm_entry(
    bm_meta: dict[str, Any],
    *,
    ranked_statuses: set[int],
    min_year: int,
    max_year: int,
    min_sr: float,
    max_sr: float,
    min_slots: int,
    use_rosu: bool,
    tag_vec: np.ndarray,
) -> dict[str, Any] | None:
    if int(bm_meta.get("mode", -1)) != 0:
        return None
    approved = bm_meta.get("approved")
    if approved is not None:
        try:
            if int(approved) not in ranked_statuses:
                return None
        except (TypeError, ValueError):
            return None

    dt = get_web_submitted_date(bm_meta)
    year = float(dt.year) if dt is not None else 2020.0
    if year < min_year or year > max_year:
        return None

    content = bm_meta.get("content")
    if not content or len(content) < 200:
        return None

    raw_sr = float(bm_meta.get("difficultyrating") or bm_meta.get("difficulty_rating") or 0.0)
    raw_aim = float(bm_meta.get("diff_aim") or 0.0)
    raw_speed = float(bm_meta.get("diff_speed") or 0.0)
    if raw_sr > 0.0 and (raw_sr < min_sr - 0.75 or raw_sr > max_sr + 0.75):
        return None

    sr, aim_sr, speed_sr = raw_sr, raw_aim, raw_speed
    if use_rosu:
        m = compute_beatmap_metrics(content=content, lazer=True, compute_speeds=False, include_strains=False)
        if m is not None and m.stars > 0.0:
            sr, aim_sr, speed_sr = float(m.stars), float(m.aim), float(m.speed)
    if sr < min_sr or sr > max_sr:
        return None

    try:
        bm = Beatmap.parse(content)
    except Exception:
        return None

    bm_id = int(bm_meta.get("beatmap_id") or 0)
    bm_set_id = int(bm_meta.get("beatmapset_id") or 0)
    uid = int(bm_meta.get("creator_id") or bm_meta.get("user_id") or 0)

    gm = extract_beat_grid_map(
        bm,
        target_sr=sr,
        aim_sr=aim_sr,
        speed_sr=speed_sr,
        year=year,
        beatmap_id=bm_id,
        beatmap_set_id=bm_set_id,
    )
    if gm is None or gm.n_slots < min_slots:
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
        "beatmap_id": bm_id,
        "beatmap_set_id": bm_set_id,
        "user_id": uid,
        "mapper_id": int(hash_mapper_id(uid, MAPPER_VOCAB_SIZE)),
        "tag_vec": tag_vec.astype(np.float16),
        "audio_digest": "",
        "audio_path": "",
        "beatmap_path": "",
    }


def _extract_single_rhythm_shard(
    repo_id: str,
    shard_relpath: str,
    out_pt: Path,
    *,
    ranked_statuses: set[int],
    min_year: int,
    max_year: int,
    min_sr: float,
    max_sr: float,
    min_slots: int,
    use_rosu: bool,
    tags_map: dict[int, np.ndarray],
    reuse_songs_dir: Path | None = None,
) -> tuple[str, int, int, float]:
    """Stream one stereo `original/` tar shard, pair `.json` with deduplicated per-song audio, save `.pt`."""
    t0 = time.time()
    if out_pt.is_file():
        obj = torch.load(out_pt, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "records" in obj and "songs" in obj:
            return shard_relpath, len(obj["records"]), len(obj["songs"]), 0.0
        n_songs = len({r.get("beatmap_set_id", i) for i, r in enumerate(obj)})
        return shard_relpath, len(obj), n_songs, 0.0

    # Optional: reuse already-extracted 100 Hz stereo HPSS-128 song tensors from a previous grid-version shard!
    reused_songs: dict[str, tuple[torch.Tensor, float]] = {}
    if reuse_songs_dir is not None:
        legacy_pt = reuse_songs_dir / out_pt.name
        if legacy_pt.is_file():
            try:
                legacy_obj = torch.load(legacy_pt, map_location="cpu", weights_only=False)
                if isinstance(legacy_obj, dict) and isinstance(legacy_obj.get("songs"), dict):
                    reused_songs = legacy_obj["songs"]
            except Exception:
                reused_songs = {}

    url = hf_hub_url(repo_id=repo_id, filename=shard_relpath, repo_type="dataset")
    zero_tags = np.zeros((TAG_DIM,), dtype=np.float32)
    records: list[dict[str, Any]] = []
    songs: dict[str, tuple[torch.Tensor, float]] = {}
    shard_prefix = out_pt.stem

    pending_stem: str | None = None
    pending_recs: list[dict[str, Any]] = []

    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        with tarfile.open(fileobj=resp.raw, mode="r|*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name
                p_name = Path(name)
                stem = p_name.stem
                ext = p_name.suffix.lower()

                if ext == ".json":
                    pending_stem = stem
                    pending_recs = []
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    try:
                        payload = json.loads(fh.read().decode("utf-8", errors="replace"))
                    except Exception:
                        continue
                    for bm_meta in (payload.get("beatmaps") or []):
                        bm_id = int(bm_meta.get("beatmap_id") or 0)
                        bm_set_id = int(bm_meta.get("beatmapset_id") or 0)
                        tv = tags_map.get(bm_id)
                        if tv is None:
                            tv = tags_map.get(bm_set_id, zero_tags)
                        rec = _parse_web_rhythm_entry(
                            bm_meta,
                            ranked_statuses=ranked_statuses,
                            min_year=min_year,
                            max_year=max_year,
                            min_sr=min_sr,
                            max_sr=max_sr,
                            min_slots=min_slots,
                            use_rosu=use_rosu,
                            tag_vec=tv,
                        )
                        if rec is not None:
                            pending_recs.append(rec)

                    # Fast path: if audio for this song is already in reused_songs, attach immediately (skip MP3 decode!)
                    song_key = f"{shard_prefix}:{stem}"
                    if pending_recs and song_key in reused_songs:
                        songs[song_key] = reused_songs[song_key]
                        for rec in pending_recs:
                            rec["song_key"] = song_key
                            records.append(rec)
                        pending_recs = []

                elif ext in _AUDIO_EXTS and pending_stem == stem and pending_recs:
                    fh = tf.extractfile(member)
                    if fh is None:
                        pending_recs = []
                        continue
                    try:
                        raw_audio = fh.read()
                        spec_i8, dur_ms = extract_stereo_hpss_spec(raw_audio, device="cpu", quantize_int8=True)
                    except Exception:
                        pending_recs = []
                        continue
                    song_key = f"{shard_prefix}:{stem}"
                    songs[song_key] = (spec_i8.contiguous(), float(dur_ms))
                    for rec in pending_recs:
                        rec["song_key"] = song_key
                        records.append(rec)
                    pending_recs = []

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pt.with_suffix(".tmp.pt")
    torch.save({"records": records, "songs": songs}, tmp)
    tmp.replace(out_pt)
    return shard_relpath, len(records), len(songs), time.time() - t0


_WORKER_TAGS_MAP: dict[int, np.ndarray] | None = None


def _init_rhythm_shard_worker() -> None:
    global _WORKER_TAGS_MAP
    torch.set_num_threads(2)
    _WORKER_TAGS_MAP = load_beatmapset_tags_map()


def _extract_rhythm_shard_worker(args_tuple: tuple) -> tuple[str, int, int, float]:
    (
        repo_id,
        shard_relpath,
        out_pt_str,
        ranked_statuses,
        min_year,
        max_year,
        min_sr,
        max_sr,
        min_slots,
        use_rosu,
        reuse_songs_dir_str,
    ) = args_tuple
    tags_map = _WORKER_TAGS_MAP if _WORKER_TAGS_MAP is not None else load_beatmapset_tags_map()
    return _extract_single_rhythm_shard(
        repo_id,
        shard_relpath,
        Path(out_pt_str),
        ranked_statuses=ranked_statuses,
        min_year=min_year,
        max_year=max_year,
        min_sr=min_sr,
        max_sr=max_sr,
        min_slots=min_slots,
        use_rosu=use_rosu,
        tags_map=tags_map,
        reuse_songs_dir=Path(reuse_songs_dir_str) if reuse_songs_dir_str else None,
    )


def extract_web_rhythm_shards(
    cache_dir: str | Path,
    *,
    repo_id: str = "project-riz/osu-beatmaps",
    subset: str = "original",
    shard_start: int = 0,
    shard_end: int = 30,
    ranked_statuses: Sequence[int] = (1, 2, 3, 4),
    min_year: int = 2014,
    max_year: int = 2026,
    min_sr: float = 2.0,
    max_sr: float = 10.5,
    min_slots: int = 128,
    use_rosu: bool = True,
    workers: int = 4,
    reuse_songs_dir: str | Path | None = None,
) -> list[Path]:
    """Download/stream stereo `original/` shards in parallel and return cached `.pt` paths."""
    if subset != "original":
        raise ValueError(f"Stage 1 pretraining requires stereo subset='original', got {subset!r}")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_files = list_repo_files(repo_id=repo_id, repo_type="dataset")
    tar_files = sorted(f for f in all_files if f.startswith(f"{subset}/") and f.endswith(".tar"))
    selected = tar_files[int(shard_start) : int(shard_end)]
    if not selected:
        raise ValueError(f"No tar shards matched {subset}/[{shard_start}:{shard_end}] in {repo_id}")

    status_set = set(int(s) for s in ranked_statuses)
    out_paths: list[Path] = []
    todo: list[tuple[str, Path]] = []
    for rel in selected:
        out_pt = cache_dir / (rel.replace("/", "_").replace(".tar", ".pt"))
        out_paths.append(out_pt)
        if not out_pt.is_file():
            todo.append((rel, out_pt))

    if todo:
        print(
            f"Extracting {len(todo)}/{len(selected)} stereo '{subset}' rhythm shards "
            f"(years {min_year}-{max_year}, SR {min_sr}-{max_sr}, workers={workers})...",
            flush=True,
        )
        t0 = time.time()
        n_done = 0
        total_maps = 0
        total_songs = 0
        job_args = [
            (
                repo_id,
                rel,
                str(out_pt),
                status_set,
                int(min_year),
                int(max_year),
                float(min_sr),
                float(max_sr),
                int(min_slots),
                bool(use_rosu),
                str(reuse_songs_dir) if reuse_songs_dir else "",
            )
            for rel, out_pt in todo
        ]
        with ProcessPoolExecutor(max_workers=max(1, int(workers)), initializer=_init_rhythm_shard_worker) as pool:
            futs = [pool.submit(_extract_rhythm_shard_worker, arg) for arg in job_args]
            for fut in as_completed(futs):
                rel, n_rec, n_s, dt = fut.result()
                n_done += 1
                total_maps += n_rec
                total_songs += n_s
                print(
                    f"  [{n_done:3d}/{len(todo)}] {rel}: {n_rec:4d} maps ({n_s:3d} stereo songs) "
                    f"in {dt:.1f}s (cum={total_maps:,} maps, {time.time() - t0:.0f}s)",
                    flush=True,
                )
    else:
        print(f"All {len(selected)} stereo '{subset}' rhythm shards already cached in {cache_dir}", flush=True)

    return out_paths


def load_cached_rhythm_shards(
    shard_paths: Sequence[Path],
    *,
    max_maps: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[torch.Tensor, float]]]:
    records: list[dict[str, Any]] = []
    songs: dict[str, tuple[torch.Tensor, float]] = {}
    for p in shard_paths:
        if not p.is_file():
            continue
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "records" in obj:
            recs = obj["records"]
            songs.update(obj.get("songs") or {})
        else:
            recs = obj
        records.extend(recs)
        if max_maps is not None and len(records) >= max_maps:
            records = records[:max_maps]
            break
    return records, songs


def pretrain_web_rhythm_conformer(args: argparse.Namespace) -> Path:
    ensure_triton_libcuda_env()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stream/load stereo web shards
    shard_paths = extract_web_rhythm_shards(
        args.shard_cache_dir,
        repo_id=args.repo_id,
        subset=args.subset,
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        min_year=args.min_year,
        max_year=args.max_year,
        min_sr=args.min_sr,
        max_sr=args.max_sr,
        min_slots=args.min_slots,
        use_rosu=args.use_rosu,
        workers=args.extract_workers,
        reuse_songs_dir=args.reuse_songs_dir,
    )
    if args.extract_only:
        print(f"Extraction complete ({len(shard_paths)} shards). Exiting due to --extract-only.", flush=True)
        return Path(args.shard_cache_dir)

    # Inspect total map/pack count without holding all shards in RAM at once (RAM-safe chunk streaming!)
    shards_per_chunk = max(1, int(args.shards_per_chunk))
    shard_chunks = [shard_paths[i : i + shards_per_chunk] for i in range(0, len(shard_paths), shards_per_chunk)]
    preload_all = len(shard_chunks) == 1
    preloaded_batcher: PackedRhythmBatcher | None = None

    t_load = time.time()
    if preload_all:
        web_records, web_songs = load_cached_rhythm_shards(shard_paths, max_maps=args.max_maps)
        tot_maps = len(web_records)
        tot_slots = sum(len(r["tokens"]) for r in web_records)
        preloaded_batcher = PackedRhythmBatcher(
            web_records,
            feature_store=None,
            song_spec_map=web_songs,
            use_spec=True,
            pack_tokens=args.pack_tokens,
            max_slots=args.max_slots,
            max_docs_per_pack=args.max_docs_per_pack,
            augment=True,
            device=device,
        )
        micros_per_epoch = preloaded_batcher.num_packs_approx()
        print(
            f"Loaded {tot_maps:,} stereo web rhythm maps ({len(web_songs):,} songs, {tot_slots / 1e6:.2f}M slots) "
            f"from {len(shard_paths)} shards in {time.time() - t_load:.1f}s",
            flush=True,
        )
    else:
        # Estimate packs/ep cleanly from first chunk without keeping all shards resident in RAM
        c0_recs, c0_songs = load_cached_rhythm_shards(shard_chunks[0])
        c0_slots = sum(min(len(r["tokens"]), args.max_slots) + 8 for r in c0_recs)
        est_packs_per_shard = max(1.0, (c0_slots / float(args.pack_tokens)) / max(1, len(shard_chunks[0])))
        micros_per_epoch = max(1, int(round(est_packs_per_shard * len(shard_paths))))
        est_maps = int(round(len(c0_recs) / max(1, len(shard_chunks[0])) * len(shard_paths)))
        print(
            f"Streaming {len(shard_paths)} stereo shards in {len(shard_chunks)} chunks of {shards_per_chunk} "
            f"(~{est_maps:,} maps, ~{micros_per_epoch} packs/ep; first chunk {len(c0_recs)} maps / {len(c0_songs)} songs "
            f"loaded in {time.time() - t_load:.1f}s)",
            flush=True,
        )
        del c0_recs, c0_songs

    # 2. Load held-out local osu!lazer validation split (apples-to-apples benchmark!)
    val_records_all = load_lazer_rhythm_records(args.val_lazer, min_slots=args.min_slots, num_workers=8)
    _tr_local, val_recs = split_records_by_song(val_records_all, val_fraction=args.val_fraction, seed=args.seed)
    val_audio_map = {
        r["audio_digest"]: r["audio_path"]
        for r in val_recs
        if r.get("audio_digest") and r.get("audio_path")
    }
    val_digests = [r["audio_digest"] for r in val_recs if r.get("audio_digest")]
    val_store = SongFeatureStore(
        args.feature_dir,
        use_spec=True,
        use_stems=False,
        use_topline=False,
        preload_digests=val_digests,
        preload_audio_paths=val_audio_map,
        spec_workers=6,
    )
    print(f"Held-out local validation split: {len(val_recs)} maps (stereo HPSS-128 cached)", flush=True)

    val_batcher = PackedRhythmBatcher(
        val_recs,
        feature_store=val_store,
        use_spec=True,
        pack_tokens=args.pack_tokens,
        max_slots=args.max_slots,
        max_docs_per_pack=args.max_docs_per_pack,
        augment=False,
        device=device,
    )

    # 3. Build model (stereo HPSS-128 pretraining; stems/topline added cleanly during fine-tune)
    cfg = RhythmConformerConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        conv_kernel=args.conv_kernel,
        dropout=args.dropout,
        spec_dim=AUDIO_SPEC_DIM,
        stems_dim=0,
        topline_dim=0,
        mapper_vocab_size=MAPPER_VOCAB_SIZE if args.use_style_cond else 0,
        tag_dim=TAG_DIM if args.use_style_cond else 0,
    )
    raw_model = RhythmConformer(cfg).to(device)
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck.get("model") or ck["ema"], strict=True)
        print(f"Resumed weights from {args.resume}", flush=True)

    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    raw_params = list(raw_model.parameters())
    ema_params = list(ema_model.parameters())

    use_compile = bool(args.compile and device.type == "cuda")
    model = torch.compile(raw_model) if use_compile else raw_model
    eval_ema_model = torch.compile(ema_model) if use_compile else ema_model

    optimizer = build_rhythm_optimizer(
        raw_model,
        optim_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        use_cuda=(device.type == "cuda"),
    )

    steps_per_epoch = max(1, int(math.ceil(micros_per_epoch / float(args.grad_acc))))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    loss_weights = RhythmLossWeights(
        nc_weight=args.w_nc,
        sv_weight=args.w_sv,
        cfg_drop_prob=args.cfg_drop_prob,
        style_drop_prob=args.style_drop_prob,
    )

    print(
        f"RhythmConformer WebPretrain: {raw_model.param_count() / 1e6:.2f}M params "
        f"(d={cfg.d_model}, L={cfg.n_layers}, H={cfg.n_heads}, k={cfg.conv_kernel}, spec={cfg.spec_dim}) | "
        f"optim={args.optimizer} T={args.pack_tokens} (~{micros_per_epoch} packs/ep, ga={args.grad_acc}) "
        f"compile={use_compile} on {device}",
        flush=True,
    )

    amp_enabled = bool(not args.fp32 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    best_val = float("inf")
    best_path = out_dir / "best.pt"
    latest_path = out_dir / "latest.pt"
    history: list[dict] = []
    global_step = 0
    train_start = time.time()

    def _iter_epoch_batches(ep_idx: int):
        if preloaded_batcher is not None:
            yield from preloaded_batcher.iter_batches(seed=args.seed + ep_idx, use_flex_mask=(device.type == "cuda"))
            return
        ep_rng = np.random.default_rng(args.seed + ep_idx * 997)
        perm_shards = [shard_paths[int(i)] for i in ep_rng.permutation(len(shard_paths))]
        for c_i in range(0, len(perm_shards), shards_per_chunk):
            chunk_paths = perm_shards[c_i : c_i + shards_per_chunk]
            c_recs, c_songs = load_cached_rhythm_shards(chunk_paths)
            if not c_recs:
                continue
            chunk_batcher = PackedRhythmBatcher(
                c_recs,
                feature_store=None,
                song_spec_map=c_songs,
                use_spec=True,
                pack_tokens=args.pack_tokens,
                max_slots=args.max_slots,
                max_docs_per_pack=args.max_docs_per_pack,
                augment=True,
                device=device,
            )
            yield from chunk_batcher.iter_batches(
                seed=args.seed + ep_idx * 100 + c_i, use_flex_mask=(device.type == "cuda")
            )
            del chunk_batcher, c_recs, c_songs

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.perf_counter()
        ep_nll = ep_f1 = 0.0
        ep_batches = ep_real_tokens = micro = 0

        for batch in _iter_epoch_batches(epoch):
            n_real = int(batch.pop("n_real_tokens", 0))
            batch.pop("n_real_songs", None)
            ep_real_tokens += n_real

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                loss, metrics = compute_rhythm_loss(model, batch, loss_weights)
                (loss / float(args.grad_acc)).backward()
            micro += 1
            ep_nll += metrics["nll"]
            ep_f1 += metrics["act_f1"]
            ep_batches += 1

            if micro >= args.grad_acc:
                torch.nn.utils.clip_grad_norm_(raw_params, args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                _update_ema(ema_params, raw_params, min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))
                micro = 0

        if micro > 0:
            torch.nn.utils.clip_grad_norm_(raw_params, args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            _update_ema(ema_params, raw_params, min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_dt = time.perf_counter() - ep_t0
        tok_s = ep_real_tokens / max(1e-3, ep_dt)

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            val_m = evaluate_rhythm_val(eval_ema_model, val_batcher, device, loss_weights, use_bf16=not args.fp32)
            e2e_m: dict[str, float] = {}
            if args.e2e_every > 0 and (epoch % args.e2e_every == 0 or epoch == args.epochs):
                e2e_m = evaluate_rhythm_generation(
                    ema_model, val_recs, val_store, device, max_maps=args.e2e_maps, max_slots=args.max_slots
                )

            elapsed = time.time() - train_start
            lr_now = scheduler.get_last_lr()[-1]
            line = (
                f"ep {epoch:3d}/{args.epochs} step {global_step:5d} lr {lr_now:.2e} "
                f"({ep_dt:.1f}s/ep, {tok_s/1e3:.0f}k slots/s) "
                f"tr_nll {ep_nll/max(1,ep_batches):.4f} (f1={ep_f1/max(1,ep_batches):.3f}) | "
                f"val_nll50 {val_m['val_nll_50']:.4f} nll100 {val_m['val_nll_100']:.4f} "
                f"f1_50={val_m['val_f1_50']:.3f} f1_100={val_m['val_f1_100']:.3f} [{elapsed:.0f}s]"
            )
            if e2e_m:
                line += (
                    f" | gen obj_ratio={e2e_m['e2e_obj_ratio']:.2f} "
                    f"nps_mae={e2e_m['e2e_nps_mae']:.2f} sl_mae={e2e_m['e2e_slider_ratio_mae']:.2f}"
                )
            print(line, flush=True)

            history.append({"epoch": epoch, "step": global_step, "ep_sec": round(ep_dt, 2), **val_m, **e2e_m})
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))
            save_rhythm_checkpoint(
                latest_path, raw_model, ema_model, step=global_step, epoch=epoch, val_metrics={**val_m, **e2e_m}
            )
            if val_m["val_nll_100"] < best_val:
                best_val = val_m["val_nll_100"]
                save_rhythm_checkpoint(
                    best_path, raw_model, ema_model, step=global_step, epoch=epoch, val_metrics={**val_m, **e2e_m}
                )

    print(f"Done. Best val_nll_100: {best_val:.4f} -> {best_path}", flush=True)
    return best_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pretrain Stage 1 RhythmConformer on project-riz/osu-beatmaps (original)")
    p.add_argument("--repo-id", default="project-riz/osu-beatmaps")
    p.add_argument("--subset", default="original", choices=("original",))
    p.add_argument("--shard-start", type=int, default=0)
    p.add_argument("--shard-end", type=int, default=30)
    p.add_argument(
        "--shard-cache-dir",
        default=str(Path.home() / ".cache" / "mapperatorinator" / "rhythm" / "web_shards_v2_snap24"),
    )
    p.add_argument(
        "--reuse-songs-dir",
        default=None,
        help="Optional legacy shard dir whose precomputed 100 Hz stereo song_spec tensors can be reused without re-decoding audio",
    )
    p.add_argument("--val-lazer", required=True)
    p.add_argument("--feature-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", default=None)
    p.add_argument("--extract-only", action="store_true")
    p.add_argument("--extract-workers", type=int, default=4)
    p.add_argument("--shards-per-chunk", type=int, default=10, help="Shards kept in RAM per streaming chunk")
    p.add_argument("--min-year", type=int, default=2014)
    p.add_argument("--max-year", type=int, default=2026)
    p.add_argument("--min-sr", type=float, default=2.0)
    p.add_argument("--max-sr", type=float, default=10.5)
    p.add_argument("--min-slots", type=int, default=128)
    p.add_argument("--max-maps", type=int, default=None)
    p.add_argument("--use-rosu", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--conv-kernel", type=int, default=15)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--use-style-cond", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-slots", type=int, default=8192)
    p.add_argument("--pack-tokens", type=int, default=12288)
    p.add_argument("--max-docs-per-pack", type=int, default=16)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--grad-acc", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=250)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--w-nc", type=float, default=0.25)
    p.add_argument("--w-sv", type=float, default=0.20)
    p.add_argument("--cfg-drop-prob", type=float, default=0.15)
    p.add_argument("--style-drop-prob", type=float, default=0.25)
    p.add_argument("--val-fraction", type=float, default=0.08)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--e2e-every", type=int, default=2)
    p.add_argument("--e2e-maps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    pretrain_web_rhythm_conformer(build_arg_parser().parse_args())
