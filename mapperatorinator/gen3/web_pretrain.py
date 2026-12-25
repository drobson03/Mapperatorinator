"""Standalone cloud-ready streaming extractor & pretrainer for Gen-3 on `project-riz/osu-beatmaps` (`original/`).

Designed to run cleanly on Runpod / cloud Linux PyTorch containers with zero local osu!lazer files
and zero Nix dependencies:
  Stage 1 (`--stage extract`): Streams stereo `original/data-XXXXXX.tar` shards in parallel across
      CPU workers, filters to modern ranked osu!standard beatmaps (`--min-sr`, `--min-year`),
      extracts 100 Hz 128-dim stereo HPSS-Mel + Onset Flux audio features, and writes resumable
      self-contained `.pt` shards (`{"records": ..., "songs": ...}`).
  Stage 2 (`--stage train`): Pretrains `Gen3Model` on cached `.pt` shards with a built-in held-out
      web validation split, high-SR upsampling, `bf16` + `torch.compile` + Muon/AdamW + EMA,
      automatic resume (`--resume auto`), and periodic full-song generation playability audits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import math
import os
from pathlib import Path
import random
import tarfile
import time
from typing import Any, Sequence

from huggingface_hub import hf_hub_url, list_repo_files
import numpy as np
import requests
from slider import Beatmap
import torch
from torch import nn
from torch.utils.data import DataLoader

from mapperatorinator.beatmap import rosu_blood
from mapperatorinator.beatmap.metrics import compute_beatmap_metrics
from mapperatorinator.dataset.metadata import get_web_submitted_date
from mapperatorinator.gen3.data import (
    Gen3Dataset,
    LengthBucketBatchSampler,
    _seq_to_compact_dict,
    collate_gen3_batch,
    load_shard_chunk,
)
from mapperatorinator.gen3.model import Gen3Config, Gen3Model, compute_gen3_loss
from mapperatorinator.gen3.sampler import sample_gen3_candidates, select_best_gen3_candidate
from mapperatorinator.gen3.schema import OBJ_CIRCLE, OBJ_SLIDER, encode_beatmap_to_gen3
from mapperatorinator.gen3.train import (
    _cosine_lr_scale,
    _load_init_weights,
    _set_lr,
    build_gen3_optimizer,
    enable_grad_checkpointing,
    evaluate_gen3_val,
    save_gen3_checkpoint,
)
from mapperatorinator.placement.model import ensure_triton_libcuda_env
from mapperatorinator.placement.styles import (
    MAPPER_VOCAB_SIZE,
    TAG_DIM,
    hash_mapper_id,
    load_beatmapset_tags_map,
)
from mapperatorinator.rhythm.audio_spec import extract_stereo_hpss_spec, sample_spec_3tap_int8
from mapperatorinator.rhythm.train import _update_ema

_AUDIO_EXTS = (".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus")


def _rosu_available() -> bool:
    try:
        rosu_blood._library()
        return True
    except ImportError:
        return False


def _parse_web_gen3_entry(
    bm_meta: dict[str, Any],
    *,
    ranked_statuses: set[int],
    min_year: int,
    max_year: int,
    min_sr: float,
    max_sr: float,
    min_steps: int,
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
    if bm.mode != 0:
        return None

    bm_id = int(bm_meta.get("beatmap_id") or 0)
    bm_set_id = int(bm_meta.get("beatmapset_id") or 0)
    uid = int(bm_meta.get("creator_id") or bm_meta.get("user_id") or 0)

    seq = encode_beatmap_to_gen3(
        bm,
        target_sr=sr,
        aim_sr=aim_sr,
        speed_sr=speed_sr,
        year=year,
        beatmap_id=bm_id,
        beatmap_set_id=bm_set_id,
        user_id=uid,
        mapper_id=int(hash_mapper_id(uid, MAPPER_VOCAB_SIZE)),
        tag_vec=tag_vec.astype(np.float16),
    )
    if seq is None or seq.n_steps < min_steps:
        return None
    return _seq_to_compact_dict(seq)


def _extract_single_gen3_shard(
    repo_id: str,
    shard_relpath: str,
    out_pt: Path,
    *,
    ranked_statuses: set[int],
    min_year: int,
    max_year: int,
    min_sr: float,
    max_sr: float,
    min_steps: int,
    use_rosu: bool,
    tags_map: dict[int, np.ndarray],
    max_retries: int = 3,
) -> tuple[str, int, int, float]:
    """Stream one stereo `original/` tar shard over HTTP, build self-contained Gen-3 `.pt` shard."""
    t0 = time.time()
    if out_pt.is_file():
        obj = torch.load(out_pt, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "records" in obj and "songs" in obj:
            return shard_relpath, len(obj["records"]), len(obj["songs"]), 0.0

    url = hf_hub_url(repo_id=repo_id, filename=shard_relpath, repo_type="dataset")
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    zero_tags = np.zeros((TAG_DIM,), dtype=np.float32)
    shard_prefix = out_pt.stem

    last_err: Exception | None = None
    for attempt in range(1, max(1, max_retries) + 1):
        records: list[dict[str, Any]] = []
        songs: dict[str, tuple[torch.Tensor, float]] = {}
        pending_stem: str | None = None
        pending_recs: list[dict[str, Any]] = []
        try:
            with requests.get(url, stream=True, headers=headers, timeout=(30, 240)) as resp:
                resp.raise_for_status()
                resp.raw.decode_content = True
                with tarfile.open(fileobj=resp.raw, mode="r|*") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        p_name = Path(member.name)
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
                                rec = _parse_web_gen3_entry(
                                    bm_meta,
                                    ranked_statuses=ranked_statuses,
                                    min_year=min_year,
                                    max_year=max_year,
                                    min_sr=min_sr,
                                    max_sr=max_sr,
                                    min_steps=min_steps,
                                    use_rosu=use_rosu,
                                    tag_vec=tv,
                                )
                                if rec is not None:
                                    pending_recs.append(rec)

                        elif ext in _AUDIO_EXTS and pending_stem == stem and pending_recs:
                            fh = tf.extractfile(member)
                            if fh is None:
                                pending_recs = []
                                continue
                            try:
                                raw_audio = fh.read()
                                spec_i8, dur_ms = extract_stereo_hpss_spec(
                                    raw_audio, device="cpu", quantize_int8=True
                                )
                            except Exception:
                                pending_recs = []
                                continue
                            song_key = f"{shard_prefix}:{stem}"
                            songs[song_key] = (spec_i8.contiguous(), float(dur_ms))
                            for rec in pending_recs:
                                rec["song_key"] = song_key
                                records.append(rec)
                            pending_recs = []
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.5 * attempt)

    if last_err is not None:
        raise RuntimeError(f"Failed to extract {shard_relpath} after {max_retries} attempts: {last_err}") from last_err

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pt.with_suffix(".pt.tmp")
    torch.save({"records": records, "songs": songs}, tmp)
    tmp.replace(out_pt)
    return shard_relpath, len(records), len(songs), time.time() - t0


_WORKER_TAGS_MAP: dict[int, np.ndarray] | None = None


def _init_shard_worker() -> None:
    global _WORKER_TAGS_MAP
    torch.set_num_threads(1)
    _WORKER_TAGS_MAP = load_beatmapset_tags_map()


def _extract_shard_worker(args_tuple: tuple) -> tuple[str, int, int, float]:
    (
        repo_id,
        shard_relpath,
        out_pt_str,
        ranked_statuses,
        min_year,
        max_year,
        min_sr,
        max_sr,
        min_steps,
        use_rosu,
    ) = args_tuple
    tags_map = _WORKER_TAGS_MAP if _WORKER_TAGS_MAP is not None else load_beatmapset_tags_map()
    return _extract_single_gen3_shard(
        repo_id,
        shard_relpath,
        Path(out_pt_str),
        ranked_statuses=ranked_statuses,
        min_year=min_year,
        max_year=max_year,
        min_sr=min_sr,
        max_sr=max_sr,
        min_steps=min_steps,
        use_rosu=use_rosu,
        tags_map=tags_map,
    )


def extract_web_gen3_shards(
    shard_dir: str | Path,
    *,
    repo_id: str = "project-riz/osu-beatmaps",
    subset: str = "original",
    shard_start: int = 0,
    shard_end: int = 120,
    ranked_statuses: Sequence[int] = (1, 2, 3, 4),
    min_year: int = 2014,
    max_year: int = 2026,
    min_sr: float = 3.0,
    max_sr: float = 10.5,
    min_steps: int = 20,
    use_rosu: bool = True,
    workers: int = 8,
) -> list[Path]:
    """Stream stereo `original/` shards in parallel into self-contained resumable Gen-3 `.pt` files."""
    if subset != "original":
        raise ValueError(f"Gen-3 requires stereo subset='original', got {subset!r}")

    if use_rosu and not _rosu_available():
        raise RuntimeError(
            "Blood rosu-pp (librosu_blood.so) failed to load; refusing to fall back to stale HF metadata. "
            "Ensure mapperatorinator/beatmap/librosu_blood.so is present or set ROSU_BLOOD_LIB "
            "(or pass --no-use-rosu explicitly)."
        )

    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Pre-warm tags.csv cache once on main process before forking workers
    _ = load_beatmapset_tags_map()

    all_files = list_repo_files(repo_id=repo_id, repo_type="dataset")
    tar_files = sorted(f for f in all_files if f.startswith(f"{subset}/") and f.endswith(".tar"))
    selected = tar_files[int(shard_start) : int(shard_end)]
    if not selected:
        raise ValueError(f"No tar shards matched {subset}/[{shard_start}:{shard_end}] in {repo_id}")

    status_set = {int(s) for s in ranked_statuses}
    out_paths: list[Path] = []
    todo: list[tuple[str, Path]] = []
    for rel in selected:
        out_pt = shard_dir / (rel.replace("/", "_").replace(".tar", ".pt"))
        out_paths.append(out_pt)
        if not out_pt.is_file():
            todo.append((rel, out_pt))

    if not todo:
        print(f"[Gen3-Web] All {len(out_paths)} shards already cached in {shard_dir}.", flush=True)
        return sorted(out_paths)

    print(
        f"[Gen3-Web] Extracting {len(todo)}/{len(selected)} stereo shards "
        f"(idx {shard_start}..{shard_end - 1}, years {min_year}-{max_year}, "
        f"SR {min_sr:.1f}-{max_sr:.1f}, rosu={use_rosu}, workers={workers}) -> {shard_dir}",
        flush=True,
    )
    t0 = time.time()
    n_done = 0
    total_maps = 0
    total_songs = 0
    failed: list[str] = []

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
            int(min_steps),
            bool(use_rosu),
        )
        for rel, out_pt in todo
    ]

    if workers <= 1 or len(job_args) <= 1:
        tags_map = load_beatmapset_tags_map()
        for rel, out_pt in todo:
            try:
                _, n_rec, n_sng, dt = _extract_single_gen3_shard(
                    repo_id,
                    rel,
                    out_pt,
                    ranked_statuses=status_set,
                    min_year=min_year,
                    max_year=max_year,
                    min_sr=min_sr,
                    max_sr=max_sr,
                    min_steps=min_steps,
                    use_rosu=use_rosu,
                    tags_map=tags_map,
                )
                n_done += 1
                total_maps += n_rec
                total_songs += n_sng
                print(
                    f"  [{n_done}/{len(todo)}] {rel}: {n_rec} maps / {n_sng} songs ({dt:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                failed.append(f"{rel}: {exc}")
                print(f"  [WARN] Failed {rel}: {exc}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(job_args)), initializer=_init_shard_worker) as pool:
            futs = {pool.submit(_extract_shard_worker, arg): arg[1] for arg in job_args}
            for fut in as_completed(futs):
                rel = futs[fut]
                try:
                    _, n_rec, n_sng, dt = fut.result()
                    n_done += 1
                    total_maps += n_rec
                    total_songs += n_sng
                    elapsed = time.time() - t0
                    rate = n_done / max(elapsed, 1e-3)
                    eta_m = (len(todo) - n_done) / max(rate, 1e-6) / 60.0
                    if n_done <= 5 or n_done % 5 == 0 or n_done == len(todo):
                        print(
                            f"  [{n_done}/{len(todo)}] {rel}: {n_rec} maps / {n_sng} songs ({dt:.1f}s) | "
                            f"tot={total_maps:,} maps | ETA={eta_m:.1f}m",
                            flush=True,
                        )
                except Exception as exc:
                    failed.append(f"{rel}: {exc}")
                    print(f"  [WARN] Failed {rel}: {exc}", flush=True)

    elapsed = time.time() - t0
    ready = sorted(p for p in out_paths if p.is_file())
    print(
        f"[Gen3-Web] Extraction finished in {elapsed / 60.0:.1f}m: "
        f"{len(ready)}/{len(selected)} shards ready, +{total_maps:,} maps, +{total_songs:,} songs"
        + (f", {len(failed)} failed" if failed else ""),
        flush=True,
    )
    return ready


def _expand_high_sr_records(
    records: list[dict[str, Any]],
    *,
    min_sr: float,
    high_sr_threshold: float,
    high_sr_repeat: int,
) -> list[dict[str, Any]]:
    """Filter by `min_sr` and optionally upsample modern high-SR maps (`>= high_sr_threshold`)."""
    out: list[dict[str, Any]] = []
    rep = max(1, int(high_sr_repeat))
    for r in records:
        sr = float(r.get("target_sr", 0.0))
        if sr < min_sr:
            continue
        out.append(r)
        if rep > 1 and sr >= high_sr_threshold:
            for _ in range(rep - 1):
                out.append(r)
    return out


@torch.no_grad()
def evaluate_web_generation(
    model: Gen3Model,
    val_records: Sequence[dict[str, Any]],
    val_songs: dict[str, tuple[torch.Tensor, float]],
    device: torch.device,
    *,
    num_songs: int = 4,
    num_candidates: int = 2,
) -> dict[str, float]:
    """Generate full songs on held-out web val maps and measure playability + geometry (works without rosu)."""
    model.eval()
    pool = [
        r for r in val_records
        if 4.5 <= float(r.get("target_sr", 0.0)) <= 6.8
        and 1200 <= len(r["slot_time_ms"]) <= 9600
        and r.get("song_key", "") in val_songs
    ]
    if not pool:
        pool = [r for r in val_records if r.get("song_key", "") in val_songs]
    chosen = pool[:num_songs]
    if not chosen:
        return {}

    use_rosu = _rosu_available()
    sr_errs, obj_ratios, slider_pcts, ov1rs, jjits, junifs, s_jits = [], [], [], [], [], [], []
    for i, rec in enumerate(chosen):
        st = np.asarray(rec["slot_time_ms"], dtype=np.float32)
        bp = np.asarray(rec["beat_pos"], dtype=np.float32)
        gc_grid = np.asarray(rec["grid_cond"], dtype=np.float32)
        spec_i8, dur_ms = val_songs[rec["song_key"]]
        spec = sample_spec_3tap_int8(spec_i8, dur_ms, st)

        cands = sample_gen3_candidates(
            model,
            spec=spec,
            grid_cond=gc_grid,
            beat_pos=bp,
            slot_time_ms=st,
            global_cond=np.asarray(rec["global_cond"], dtype=np.float32),
            slider_multiplier=float(rec["slider_multiplier"]),
            mapper_id=int(rec.get("mapper_id", 0)),
            pos_tag_vec=np.asarray(rec.get("tag_vec"), dtype=np.float32) if rec.get("tag_vec") is not None else None,
            num_candidates=num_candidates,
            temperature=0.88,
            top_p=0.92,
            cfg_scale=1.2,
            rhythm_cfg_scale=1.0,
            apply_physics=True,
            seed=200 + i,
            device=device,
        )
        osu_kwargs = dict(
            circle_size=float(rec["circle_size"]),
            approach_rate=float(rec["approach_rate"]),
            overall_difficulty=float(rec["overall_difficulty"]),
            hp_drain_rate=float(rec["hp_drain_rate"]),
            slider_multiplier=float(rec["slider_multiplier"]),
        )
        _, info, best_idx = select_best_gen3_candidate(
            cands,
            slot_time_ms=st,
            beat_pos=bp,
            redlines=rec["redlines"],
            target_sr=float(rec["target_sr"]),
            osu_kwargs=osu_kwargs,
        )
        evs = cands[best_idx]
        gt_objs = int(np.asarray(rec["is_obj"]).sum())
        if use_rosu and info.get("sr"):
            sr_errs.append(abs(float(info["sr"]) - float(rec["target_sr"])))
        if gt_objs > 0:
            obj_ratios.append(len(evs) / float(gt_objs))
        if evs:
            n_s = sum(1 for e in evs if e["obj_type"] == OBJ_SLIDER)
            slider_pcts.append(100.0 * n_s / float(len(evs)))
        if "ov1r_pct" in info:
            ov1rs.append(float(info["ov1r_pct"]))

        j_dists, s_angs = [], []
        for j in range(1, len(evs)):
            dt = max(1.0, float(evs[j]["time_ms"]) - float(evs[j - 1]["end_time_ms"]))
            d = math.hypot(evs[j]["x"] - evs[j - 1]["x"], evs[j]["y"] - evs[j - 1]["y"])
            if 140.0 <= dt <= 260.0 and d >= 55.0:
                j_dists.append(d)
            if (
                j >= 2
                and evs[j - 2]["obj_type"] == OBJ_CIRCLE
                and evs[j - 1]["obj_type"] == OBJ_CIRCLE
                and evs[j]["obj_type"] == OBJ_CIRCLE
            ):
                dt1 = float(evs[j - 1]["time_ms"]) - float(evs[j - 2]["time_ms"])
                dt2 = float(evs[j]["time_ms"]) - float(evs[j - 1]["time_ms"])
                if dt1 <= 115.0 and dt2 <= 115.0:
                    v1 = (evs[j - 1]["x"] - evs[j - 2]["x"], evs[j - 1]["y"] - evs[j - 2]["y"])
                    v2 = (evs[j]["x"] - evs[j - 1]["x"], evs[j]["y"] - evs[j - 1]["y"])
                    n1, n2 = math.hypot(*v1), math.hypot(*v2)
                    if n1 > 12.0 and n2 > 12.0:
                        ca = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
                        s_angs.append(math.degrees(math.acos(ca)))
        if len(j_dists) >= 6:
            ratios = [abs(b - a) / (0.5 * (a + b)) for a, b in zip(j_dists[:-1], j_dists[1:]) if a + b > 1e-3]
            if ratios:
                jjits.append(float(np.median(ratios)))
                junifs.append(float(np.mean([r <= 0.20 for r in ratios])) * 100.0)
        if s_angs:
            s_jits.append(float(np.mean(s_angs)))

    out: dict[str, float] = {}
    if sr_errs:
        out["gen_sr_mae"] = round(float(np.mean(sr_errs)), 3)
    if obj_ratios:
        out["gen_obj_ratio"] = round(float(np.mean(obj_ratios)), 3)
    if slider_pcts:
        out["gen_slider_pct"] = round(float(np.mean(slider_pcts)), 1)
    if ov1rs:
        out["gen_ov1r_pct"] = round(float(np.mean(ov1rs)), 1)
    if jjits:
        out["gen_j_jit"] = round(float(np.mean(jjits)), 3)
    if junifs:
        out["gen_j_unif_pct"] = round(float(np.mean(junifs)), 1)
    if s_jits:
        out["gen_stream_deg"] = round(float(np.mean(s_jits)), 1)
    return out


def pretrain_gen3_on_web_shards(args: argparse.Namespace) -> Path:
    """Standalone GPU pretrainer over cached self-contained (or joined) Gen-3 `.pt` shards."""
    ensure_triton_libcuda_env()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    shard_dir = Path(args.shard_dir)
    all_shards = sorted(shard_dir.glob("original_data-*.pt"))
    if args.max_train_shards > 0:
        all_shards = all_shards[: args.max_train_shards]
    if len(all_shards) < 2:
        raise FileNotFoundError(
            f"Need at least 2 Gen-3 shards in {shard_dir} (found {len(all_shards)}). Run --stage extract first."
        )

    n_val_shards = max(1, min(int(args.val_shards), len(all_shards) // 5 or 1))
    val_shard_paths = all_shards[-n_val_shards:]
    train_shard_paths = all_shards[:-n_val_shards]

    print(
        f"[Gen3-Web] Loading {len(val_shard_paths)} held-out validation shard(s) "
        f"({val_shard_paths[0].name}..{val_shard_paths[-1].name}); "
        f"{len(train_shard_paths)} train shard(s).",
        flush=True,
    )
    val_recs_raw, val_songs = load_shard_chunk(val_shard_paths)
    val_recs = [r for r in val_recs_raw if float(r.get("target_sr", 0.0)) >= args.min_sr]
    if args.max_val_maps > 0 and len(val_recs) > args.max_val_maps:
        val_recs = val_recs[: args.max_val_maps]
    if not val_recs:
        raise RuntimeError(f"Zero validation maps survived min_sr={args.min_sr} in {val_shard_paths}")

    val_ds = Gen3Dataset(
        val_recs,
        song_specs=val_songs,
        max_slots=args.max_slots,
        max_steps=args.max_steps,
        augment=False,
        seed=args.seed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=LengthBucketBatchSampler(val_recs, args.batch_size, drop_last=False, seed=args.seed),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_gen3_batch,
    )
    print(f"[Gen3-Web] Held-out val set: {len(val_recs):,} maps ({len(val_songs):,} songs).", flush=True)

    cfg = Gen3Config(
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_fine_layers=args.enc_fine_layers,
        enc_coarse_layers=args.enc_coarse_layers,
        dec_layers=args.dec_layers,
        d_inner=args.d_inner,
        inner_layers=args.inner_layers,
        dropout=args.dropout,
        stems_dim=0,
        topline_dim=0,
    )
    model = Gen3Model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Gen3-Web] Model: {n_params / 1e6:.2f}M params | d={args.d_model} L={args.dec_layers} | "
        f"device={device} | muon={hasattr(torch.optim, 'Muon')}",
        flush=True,
    )

    if args.init_ckpt:
        _load_init_weights(model, Path(args.init_ckpt))

    if args.grad_checkpoint:
        enable_grad_checkpointing(model)

    ema_model = copy.deepcopy(model).eval()
    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)
    ema_params = tuple(ema_model.parameters())
    model_params = tuple(model.parameters())

    optimizers = build_gen3_optimizer(
        model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=args.weight_decay
    )
    base_lrs = [o.param_groups[0]["lr"] for o in optimizers]

    start_epoch = 1
    global_step = 0
    best_val = float("inf")

    resume_path: Path | None = None
    if args.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.is_file():
            resume_path = cand
    elif args.resume:
        cand = Path(args.resume)
        if cand.is_file():
            resume_path = cand

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()})
        if ckpt.get("ema_model") is not None:
            ema_model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ckpt["ema_model"].items()})
        for opt, st in zip(optimizers, ckpt.get("optimizers", [])):
            opt.load_state_dict(st)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("best_val", float("inf")))
        print(
            f"[Gen3-Web] Resumed from {resume_path} -> epoch={start_epoch}, step={global_step}, best_val={best_val:.4f}",
            flush=True,
        )

    train_model: nn.Module = torch.compile(model) if (args.compile and device.type == "cuda") else model

    # Estimate maps/epoch from a quick sample of train shards (fallback to val density)
    sample_idx = sorted({int(i * (len(train_shard_paths) - 1) / 3) for i in range(min(4, len(train_shard_paths)))})
    sample_counts: list[int] = []
    for si in sample_idx:
        try:
            d_s = torch.load(train_shard_paths[si], map_location="cpu", weights_only=False)
            sample_counts.append(len(d_s.get("records", [])))
            del d_s
        except Exception:
            pass
    avg_per_shard = float(np.mean(sample_counts)) if sample_counts else max(100.0, len(val_recs_raw) / max(1, len(val_shard_paths)))
    high_sr_frac = float(np.mean([float(r.get("target_sr", 0.0)) >= args.high_sr_threshold for r in val_recs]))
    mult = 1.0 + max(0, int(args.high_sr_repeat) - 1) * high_sr_frac
    est_maps_per_ep = int(len(train_shard_paths) * avg_per_shard * mult)
    est_steps_per_ep = max(1, est_maps_per_ep // max(1, args.batch_size * args.grad_accum))
    total_opt_steps = max(100, est_steps_per_ep * args.epochs)
    print(
        f"[Gen3-Web] Schedule: epochs={start_epoch}..{args.epochs} | eff_bs={args.batch_size * args.grad_accum} "
        f"({args.batch_size}x{args.grad_accum}) | max_slots={args.max_slots} max_steps={args.max_steps} | "
        f"est_steps/ep={est_steps_per_ep:,} total_steps={total_opt_steps:,} | "
        f"high_sr>={args.high_sr_threshold} x{args.high_sr_repeat}",
        flush=True,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if use_bf16
        else (lambda: torch.amp.autocast("cpu", enabled=False))
    )

    t_run_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.time()
        train_model.train()
        ep_sums: dict[str, float] = {}
        ep_batches = 0
        ep_maps = 0

        shuffled_shards = list(train_shard_paths)
        random.Random(args.seed + epoch).shuffle(shuffled_shards)
        chunks = [
            shuffled_shards[i : i + args.shards_per_chunk]
            for i in range(0, len(shuffled_shards), args.shards_per_chunk)
        ]

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        accum_count = 0

        for chunk_i, chunk in enumerate(chunks):
            recs_raw, songs = load_shard_chunk(chunk)
            recs = _expand_high_sr_records(
                recs_raw,
                min_sr=args.min_sr,
                high_sr_threshold=args.high_sr_threshold,
                high_sr_repeat=args.high_sr_repeat,
            )
            if len(recs) < args.batch_size:
                del recs_raw, recs, songs
                continue

            ds = Gen3Dataset(
                recs,
                song_specs=songs,
                max_slots=args.max_slots,
                max_steps=args.max_steps,
                augment=True,
                seed=args.seed + epoch * 37 + chunk_i,
            )
            batch_sampler = LengthBucketBatchSampler(
                ds.records,
                args.batch_size,
                drop_last=True,
                seed=args.seed + epoch * 101 + chunk_i,
            )
            loader = DataLoader(
                ds,
                batch_sampler=batch_sampler,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
                collate_fn=collate_gen3_batch,
            )

            for batch in loader:
                batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with autocast_ctx():
                    preds = train_model(
                        batch_dev,
                        cond_drop_prob=args.cond_drop,
                        style_drop_prob=args.style_drop,
                    )
                    loss, stats = compute_gen3_loss(preds, batch_dev, label_smoothing=args.label_smoothing)
                    if not torch.isfinite(loss):
                        print(f"  [WARN] Non-finite loss at ep {epoch:02d} step {global_step:05d}; skipping microbatch", flush=True)
                        continue
                    loss_scaled = loss / float(args.grad_accum)

                loss_scaled.backward()
                accum_count += 1
                ep_batches += 1
                ep_maps += int(batch_dev["spec"].shape[0])
                for k, v in stats.items():
                    ep_sums[k] = ep_sums.get(k, 0.0) + v

                if accum_count >= args.grad_accum:
                    lr_scale = _cosine_lr_scale(global_step, args.warmup_steps, total_opt_steps)
                    _set_lr(optimizers, base_lrs, lr_scale)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if not torch.isfinite(grad_norm):
                        print(f"  [WARN] Non-finite grad_norm at ep {epoch:02d} step {global_step:05d}; skipping opt.step()", flush=True)
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)
                        accum_count = 0
                        continue
                    for opt in optimizers:
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                    _update_ema(ema_params, model_params, decay=args.ema_decay)
                    global_step += 1
                    accum_count = 0

                    if global_step % args.log_every == 0:
                        avg_l = ep_sums["loss"] / max(1, ep_batches)
                        dt_ep = max(1e-3, time.time() - t_ep)
                        mps = ep_maps / dt_ep
                        vram = (
                            f" | vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB"
                            if device.type == "cuda"
                            else ""
                        )
                        print(
                            f"  ep {epoch:02d}/{args.epochs} step {global_step:05d} "
                            f"[chunk {chunk_i + 1}/{len(chunks)}] | "
                            f"loss={avg_l:.4f} (d={ep_sums['delta'] / ep_batches:.3f} "
                            f"t={ep_sums['type'] / ep_batches:.3f} r={ep_sums['dist'] / ep_batches:.3f} "
                            f"a={ep_sums['angle'] / ep_batches:.3f} c={ep_sums['curve'] / ep_batches:.3f}) | "
                            f"lr_s={lr_scale:.3f} | {mps:.1f} maps/s{vram}",
                            flush=True,
                        )

                    if args.max_steps_run > 0 and global_step >= args.max_steps_run:
                        break

            del recs_raw, recs, songs, ds, loader
            if args.max_steps_run > 0 and global_step >= args.max_steps_run:
                break

        if accum_count > 0:
            lr_scale = _cosine_lr_scale(global_step, args.warmup_steps, total_opt_steps)
            _set_lr(optimizers, base_lrs, lr_scale)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(grad_norm):
                for opt in optimizers:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                _update_ema(ema_params, model_params, decay=args.ema_decay)
                global_step += 1
            else:
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)

        train_avg = {f"train_{k}": round(v / max(1, ep_batches), 4) for k, v in ep_sums.items()}
        val_stats = evaluate_gen3_val(ema_model, val_loader, device)
        val_loss = float(val_stats.get("loss", float("inf")))

        gen_stats: dict[str, float] = {}
        if args.gen_eval_every > 0 and (epoch % args.gen_eval_every == 0 or epoch == args.epochs):
            gen_stats = evaluate_web_generation(
                ema_model, val_recs, val_songs, device, num_songs=args.gen_eval_songs, num_candidates=2
            )

        elapsed = round(time.time() - t_ep, 1)
        ep_done = epoch - start_epoch + 1
        rem_ep = args.epochs - epoch
        eta_hr = ((time.time() - t_run_start) / max(1, ep_done)) * rem_ep / 3600.0
        row = {
            "epoch": epoch,
            "step": global_step,
            "maps": ep_maps,
            "elapsed_s": elapsed,
            "eta_hr": round(eta_hr, 2),
            **train_avg,
            **{f"val_{k}": v for k, v in val_stats.items()},
            **gen_stats,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[Gen3-Web] Epoch {epoch:02d}/{args.epochs} ({elapsed}s, ETA {eta_hr:.2f}h): {json.dumps(row)}", flush=True)

        save_gen3_checkpoint(
            out_dir / "latest.pt",
            model,
            ema_model,
            optimizers,
            epoch=epoch,
            step=global_step,
            best_val=min(best_val, val_loss),
        )
        if val_loss < best_val:
            best_val = val_loss
            save_gen3_checkpoint(
                out_dir / "best.pt",
                model,
                ema_model,
                optimizers,
                epoch=epoch,
                step=global_step,
                best_val=best_val,
            )
        if args.save_every > 0 and epoch % args.save_every == 0:
            save_gen3_checkpoint(
                out_dir / f"epoch_{epoch:02d}.pt",
                model,
                ema_model,
                optimizers,
                epoch=epoch,
                step=global_step,
                best_val=best_val,
            )

        if args.max_steps_run > 0 and global_step >= args.max_steps_run:
            break

    print(f"[Gen3-Web] TRAIN_DONE best_val={best_val:.4f} -> {out_dir / 'best.pt'}", flush=True)
    return out_dir / "best.pt"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cloud-ready streaming extractor & pretrainer for Gen-3 on project-riz/osu-beatmaps (original/)"
    )
    p.add_argument("--stage", choices=["extract", "train", "both"], default="both")
    p.add_argument("--repo-id", default="project-riz/osu-beatmaps")
    p.add_argument("--shard-dir", default="/workspace/gen3_shards")
    p.add_argument("--out-dir", default="/workspace/experiments/gen3-pretrain")

    # Extraction controls
    p.add_argument("--shard-start", type=int, default=0)
    p.add_argument("--shard-end", type=int, default=120)
    p.add_argument("--min-year", type=int, default=2014)
    p.add_argument("--max-year", type=int, default=2026)
    p.add_argument("--min-sr", type=float, default=3.0)
    p.add_argument("--max-sr", type=float, default=10.5)
    p.add_argument("--min-steps", type=int, default=20)
    p.add_argument(
        "--use-rosu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rate every beatmap with exact current-rework Blood rosu-pp (default: on).",
    )
    p.add_argument("--workers", type=int, default=8)

    # Training data & split
    p.add_argument("--max-train-shards", type=int, default=0, help="0 = use all shards in --shard-dir")
    p.add_argument("--val-shards", type=int, default=2)
    p.add_argument("--max-val-maps", type=int, default=600)
    p.add_argument("--shards-per-chunk", type=int, default=16)
    p.add_argument("--high-sr-threshold", type=float, default=4.5)
    p.add_argument("--high-sr-repeat", type=int, default=2)

    # Model size
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--enc-fine-layers", type=int, default=4)
    p.add_argument("--enc-coarse-layers", type=int, default=4)
    p.add_argument("--dec-layers", type=int, default=12)
    p.add_argument("--d-inner", type=int, default=384)
    p.add_argument("--inner-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.08)
    p.add_argument("--label-smoothing", type=float, default=0.03)

    # Optimization & schedule
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--resume", default="auto", help="'auto' resumes from <out-dir>/latest.pt if present")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-slots", type=int, default=12288)
    p.add_argument("--max-steps", type=int, default=2048)
    p.add_argument("--lr-muon", type=float, default=1.5e-3)
    p.add_argument("--lr-adam", type=float, default=3.0e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--cond-drop", type=float, default=0.12)
    p.add_argument("--style-drop", type=float, default=0.20)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--gen-eval-every", type=int, default=4)
    p.add_argument("--gen-eval-songs", type=int, default=4)
    p.add_argument("--max-steps-run", type=int, default=0, help="Stop after N optimizer steps (0 = full epochs; useful for dry runs)")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.stage in ("extract", "both"):
        extract_web_gen3_shards(
            args.shard_dir,
            repo_id=args.repo_id,
            shard_start=args.shard_start,
            shard_end=args.shard_end,
            min_year=args.min_year,
            max_year=args.max_year,
            min_sr=args.min_sr,
            max_sr=args.max_sr,
            min_steps=args.min_steps,
            use_rosu=args.use_rosu,
            workers=args.workers,
        )
    if args.stage in ("train", "both"):
        pretrain_gen3_on_web_shards(args)


if __name__ == "__main__":
    main()
