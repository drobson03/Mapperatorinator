"""Streaming `project-riz/osu-beatmaps` (`original/` subset) parser & pretrainer for Stage 2 Placement DiT v2.

Extracts compact audio-free PlacementBeatmap records (~60 KB/map, zero MP3 bytes stored on disk)
from `project-riz/osu-beatmaps` (`original/data-XXXXXX.tar` shards) into resumable local `.pt` shards,
then pretrains PlacementDiT v2 using fixed-shape packed `flex_attention` + `torch.compile` + Muon
while evaluating live against a held-out local osu!lazer validation split.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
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
from torch.utils.data import DataLoader

from mapperatorinator.beatmap.metrics import compute_beatmap_metrics
from mapperatorinator.dataset.metadata import get_web_submitted_date
from mapperatorinator.placement.data import (
    PlacementDataset,
    collate_placement_batch,
    load_lazer_records,
    split_records_by_song,
)
from mapperatorinator.placement.loss import PlacementLossWeights, compute_placement_loss
from mapperatorinator.placement.model import PlacementDiT, PlacementDiTConfig, ensure_triton_libcuda_env
from mapperatorinator.placement.packed import PackedPlacementBatcher
from mapperatorinator.placement.schema import extract_placement_beatmap
from mapperatorinator.placement.styles import (
    MAPPER_VOCAB_SIZE,
    TAG_DIM,
    hash_mapper_id,
    load_beatmapset_tags_map,
)
from mapperatorinator.placement.train import (
    _update_ema,
    build_placement_optimizer,
    evaluate_end_to_end_maps,
    evaluate_val_loss,
    save_placement_checkpoint,
)


def _parse_web_beatmap_entry(
    bm_meta: dict[str, Any],
    *,
    ranked_statuses: set[int],
    min_year: int,
    max_year: int,
    min_sr: float,
    max_sr: float,
    min_objects: int,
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
    # Quick coarse pre-filter before Rust rosu-pp / slider parsing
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

    pm = extract_placement_beatmap(
        bm,
        target_sr=sr,
        aim_sr=aim_sr,
        speed_sr=speed_sr,
        year=year,
        beatmap_id=bm_id,
        beatmap_set_id=bm_set_id,
    )
    if pm is None or pm.n_objects < min_objects:
        return None

    return {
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
        "beatmap_id": bm_id,
        "beatmap_set_id": bm_set_id,
        "user_id": uid,
        "mapper_id": int(hash_mapper_id(uid, MAPPER_VOCAB_SIZE)),
        "tag_vec": tag_vec.astype(np.float16),
        "audio_path": "",
        "beatmap_path": "",
    }


def _extract_single_shard(
    repo_id: str,
    shard_relpath: str,
    out_pt: Path,
    *,
    ranked_statuses: set[int],
    min_year: int,
    max_year: int,
    min_sr: float,
    max_sr: float,
    min_objects: int,
    use_rosu: bool,
    tags_map: dict[int, np.ndarray],
) -> tuple[str, int, float]:
    """Stream one tar shard over HTTP, parse only `.json` beatmap entries (skipping MP3 bytes), save `.pt`."""
    t0 = time.time()
    if out_pt.is_file():
        recs = torch.load(out_pt, map_location="cpu", weights_only=False)
        return shard_relpath, len(recs), 0.0

    url = hf_hub_url(repo_id=repo_id, filename=shard_relpath, repo_type="dataset")
    zero_tags = np.zeros((TAG_DIM,), dtype=np.float32)
    records: list[dict[str, Any]] = []

    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        with tarfile.open(fileobj=resp.raw, mode="r|*") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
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
                    rec = _parse_web_beatmap_entry(
                        bm_meta,
                        ranked_statuses=ranked_statuses,
                        min_year=min_year,
                        max_year=max_year,
                        min_sr=min_sr,
                        max_sr=max_sr,
                        min_objects=min_objects,
                        use_rosu=use_rosu,
                        tag_vec=tv,
                    )
                    if rec is not None:
                        records.append(rec)

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pt.with_suffix(".tmp.pt")
    torch.save(records, tmp)
    tmp.replace(out_pt)
    return shard_relpath, len(records), time.time() - t0


_WORKER_TAGS_MAP: dict[int, np.ndarray] | None = None


def _init_shard_worker() -> None:
    global _WORKER_TAGS_MAP
    _WORKER_TAGS_MAP = load_beatmapset_tags_map()


def _extract_shard_worker(args_tuple: tuple) -> tuple[str, int, float]:
    (
        repo_id,
        shard_relpath,
        out_pt_str,
        ranked_statuses,
        min_year,
        max_year,
        min_sr,
        max_sr,
        min_objects,
        use_rosu,
    ) = args_tuple
    tags_map = _WORKER_TAGS_MAP if _WORKER_TAGS_MAP is not None else load_beatmapset_tags_map()
    return _extract_single_shard(
        repo_id,
        shard_relpath,
        Path(out_pt_str),
        ranked_statuses=ranked_statuses,
        min_year=min_year,
        max_year=max_year,
        min_sr=min_sr,
        max_sr=max_sr,
        min_objects=min_objects,
        use_rosu=use_rosu,
        tags_map=tags_map,
    )


def extract_web_placement_shards(
    cache_dir: str | Path,
    *,
    repo_id: str = "project-riz/osu-beatmaps",
    subset: str = "original",
    shard_start: int = 0,
    shard_end: int = 60,
    ranked_statuses: Sequence[int] = (1, 2, 3, 4),
    min_year: int = 2014,
    max_year: int = 2026,
    min_sr: float = 2.0,
    max_sr: float = 10.5,
    min_objects: int = 48,
    use_rosu: bool = True,
    download_workers: int = 4,
) -> list[Path]:
    """Stream-extract `project-riz/osu-beatmaps` shards into resumable local `.pt` files (zero MP3 disk usage)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    prefix = subset.strip("/") + "/"
    all_shards = sorted(f for f in list_repo_files(repo_id, repo_type="dataset") if f.startswith(prefix) and f.endswith(".tar"))
    selected = all_shards[shard_start:shard_end]
    if not selected:
        raise ValueError(f"No shards found for {repo_id}/{prefix} in [{shard_start}:{shard_end}]")

    status_set = set(int(s) for s in ranked_statuses)
    out_paths = [cache_dir / f"{subset}_{Path(s).stem}.pt" for s in selected]
    todo = [(s, p) for s, p in zip(selected, out_paths) if not p.is_file()]
    if todo:
        workers = max(1, min(int(download_workers), len(todo)))
        print(
            f"Streaming {len(todo)}/{len(selected)} shards from {repo_id}/{subset} "
            f"(min_year={min_year}, sr=[{min_sr},{max_sr}], rosu={use_rosu}, procs={workers})...",
            flush=True,
        )
        done_maps = 0
        done_shards = 0
        if workers == 1:
            tags_map = load_beatmapset_tags_map()
            for s, p in todo:
                s_name, n_recs, dt = _extract_single_shard(
                    repo_id,
                    s,
                    p,
                    ranked_statuses=status_set,
                    min_year=min_year,
                    max_year=max_year,
                    min_sr=min_sr,
                    max_sr=max_sr,
                    min_objects=min_objects,
                    use_rosu=use_rosu,
                    tags_map=tags_map,
                )
                done_shards += 1
                done_maps += n_recs
                print(
                    f"  extracted {done_shards}/{len(todo)} shards "
                    f"({s_name}: +{n_recs} maps in {dt:.1f}s, total +{done_maps} maps)",
                    flush=True,
                )
        else:
            job_args = [
                (repo_id, s, str(p), status_set, min_year, max_year, min_sr, max_sr, min_objects, use_rosu)
                for s, p in todo
            ]
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_shard_worker) as pool:
                futs = [pool.submit(_extract_shard_worker, a) for a in job_args]
                for fut in as_completed(futs):
                    s_name, n_recs, dt = fut.result()
                    done_shards += 1
                    done_maps += n_recs
                    if done_shards % 3 == 0 or done_shards == len(todo):
                        print(
                            f"  extracted {done_shards}/{len(todo)} shards "
                            f"({s_name}: +{n_recs} maps in {dt:.1f}s, total +{done_maps} maps)",
                            flush=True,
                        )
    return out_paths


def pretrain_on_web_shards(args: argparse.Namespace) -> Path:
    ensure_triton_libcuda_env()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = extract_web_placement_shards(
        args.cache_dir,
        repo_id=args.repo_id,
        subset=args.subset,
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        min_year=args.min_year,
        max_year=args.max_year,
        min_sr=args.min_sr,
        max_sr=args.max_sr,
        min_objects=args.min_objects,
        use_rosu=not args.no_rosu,
        download_workers=args.download_workers,
    )

    # Load held-out local osu!lazer validation split (zero leakage: exclude any val BeatmapSetId from pretrain!)
    lazer_records = load_lazer_records(args.lazer, min_objects=24, feature_dir=None, num_workers=8)
    _lazer_train, val_recs = split_records_by_song(lazer_records, val_fraction=0.08, seed=args.seed)
    val_set_ids = {int(r["beatmap_set_id"]) for r in val_recs if int(r["beatmap_set_id"]) > 0}

    t0 = time.time()
    train_recs: list[dict[str, Any]] = []
    seen_bm_ids: set[int] = set()
    for sp in shard_paths:
        recs = torch.load(sp, map_location="cpu", weights_only=False)
        for r in recs:
            sid = int(r.get("beatmap_set_id", 0))
            bid = int(r.get("beatmap_id", 0))
            if sid in val_set_ids or (bid > 0 and bid in seen_bm_ids):
                continue
            if bid > 0:
                seen_bm_ids.add(bid)
            train_recs.append(r)

    total_objs = sum(min(len(r["obj_type"]), args.max_seq_len) for r in train_recs)
    n_tagged = sum(1 for r in train_recs if float(np.abs(r.get("tag_vec", 0)).sum()) > 1e-4)
    print(
        f"Loaded {len(train_recs)} web pretrain maps ({total_objs / 1e6:.2f}M objects, "
        f"{n_tagged} tagged) + {len(val_recs)} local held-out val maps in {time.time() - t0:.1f}s",
        flush=True,
    )

    packed_batcher = PackedPlacementBatcher(
        train_recs,
        pack_tokens=args.pack_tokens,
        max_seq_len=args.max_seq_len,
        max_docs_per_pack=args.max_docs_per_pack,
        augment=True,
        use_audio=False,
        device=device,
    )
    micros_per_epoch = packed_batcher.num_packs_approx()

    val_ds = PlacementDataset(val_recs, max_seq_len=args.max_seq_len, augment=False, use_audio=False)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"), collate_fn=collate_placement_batch)

    cfg = PlacementDiTConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        audio_dim=0,
        coord_freq_dim=args.coord_freq_dim,
        mapper_vocab_size=MAPPER_VOCAB_SIZE if args.use_style_cond else 0,
        tag_dim=TAG_DIM if args.use_style_cond else 0,
    )
    raw_model = PlacementDiT(cfg).to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    raw_params = list(raw_model.parameters())
    ema_params = list(ema_model.parameters())

    use_compile = bool(args.compile and device.type == "cuda")
    model = torch.compile(raw_model) if use_compile else raw_model

    optimizer = build_placement_optimizer(
        raw_model,
        optim_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        use_cuda=(device.type == "cuda"),
    )

    steps_per_epoch = max(1, int(math.ceil(micros_per_epoch / float(args.grad_acc))))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 15))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    loss_weights = PlacementLossWeights()

    print(
        f"Web Pretrain PlacementDiT: {raw_model.param_count() / 1e6:.2f}M params "
        f"(d={cfg.d_model}, L={cfg.n_layers}, H={cfg.n_heads}, fourier={cfg.coord_freq_dim}) | "
        f"optim={args.optimizer} T={args.pack_tokens} (~{micros_per_epoch} packs/ep, ga={args.grad_acc}, "
        f"total_steps={total_steps}) on {device}",
        flush=True,
    )

    amp_enabled = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    best_val = float("inf")
    best_path = out_dir / "best.pt"
    latest_path = out_dir / "latest.pt"
    history: list[dict] = []
    global_step = 0
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.perf_counter()
        ep_loss = ep_h = ep_s = ep_j = 0.0
        ep_batches = ep_real_tokens = micro = 0

        for batch in packed_batcher.iter_batches(seed=args.seed + epoch, use_flex_mask=True):
            n_real = int(batch.pop("n_real_tokens", 0))
            batch.pop("n_real_songs", None)
            ep_real_tokens += n_real

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                loss, metrics = compute_placement_loss(model, batch, loss_weights)
                (loss / float(args.grad_acc)).backward()
            micro += 1
            ep_loss += metrics["loss"]
            ep_h += metrics["loss_head"]
            ep_s += metrics["loss_slider"]
            ep_j += metrics["loss_jump"]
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
            val_m = evaluate_val_loss(ema_model, val_loader, device, loss_weights)
            e2e_m: dict[str, float] = {}
            if args.e2e_every > 0 and (epoch % args.e2e_every == 0 or epoch == args.epochs):
                e2e_m = evaluate_end_to_end_maps(
                    ema_model, val_recs, device, max_maps=args.e2e_maps, num_candidates=args.e2e_candidates
                )
            elapsed = time.time() - train_start
            lr_now = scheduler.get_last_lr()[-1]
            line = (
                f"ep {epoch:3d}/{args.epochs} step {global_step:5d} lr {lr_now:.2e} "
                f"({ep_dt:.1f}s/ep, {tok_s/1e3:.0f}k tok/s) "
                f"tr {ep_loss/max(1,ep_batches):.4f} | val {val_m['loss']:.4f} "
                f"(h={val_m['loss_head']:.3f} s={val_m['loss_slider']:.3f} j={val_m['loss_jump']:.3f} "
                f"fl={val_m['loss_flow']:.3f} st={val_m['loss_stack']:.3f}) [{elapsed:.0f}s]"
            )
            if e2e_m:
                line += (
                    f" | e2e SR_MAE={e2e_m['e2e_sr_mae']:.2f}* tp={e2e_m['e2e_teleports']:.2f} "
                    f"xscr={e2e_m['e2e_cross_screen']:.2f} 180={e2e_m['e2e_fast_180']:.2f} "
                    f"slop={e2e_m['e2e_sloppy_stacks']:.1f} jit={e2e_m['e2e_stream_jitter_deg']:.1f}deg"
                )
            print(line, flush=True)
            history.append({"epoch": epoch, "step": global_step, "ep_sec": round(ep_dt, 2), "tok_per_sec": round(tok_s, 1), **val_m, **e2e_m})
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))
            save_placement_checkpoint(latest_path, raw_model, ema_model, step=global_step, epoch=epoch, val_metrics={**val_m, **e2e_m})
            if val_m["loss"] < best_val:
                best_val = val_m["loss"]
                save_placement_checkpoint(best_path, raw_model, ema_model, step=global_step, epoch=epoch, val_metrics={**val_m, **e2e_m})

    print(f"Done web pretrain. Best val loss: {best_val:.4f} -> {best_path}", flush=True)
    return best_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stream-extract and pretrain PlacementDiT v2 on project-riz/osu-beatmaps")
    p.add_argument("--lazer", required=True, help="Local osu!lazer index dir (used strictly for held-out val split)")
    p.add_argument("--cache-dir", required=True, help="Directory for compact resumable .pt shard caches (no MP3 stored)")
    p.add_argument("--output-dir", required=True, help="Checkpoint & logs output directory")
    p.add_argument("--repo-id", default="project-riz/osu-beatmaps")
    p.add_argument("--subset", default="original", choices=("original", "compressed"))
    p.add_argument("--shard-start", type=int, default=0)
    p.add_argument("--shard-end", type=int, default=60)
    p.add_argument("--min-year", type=int, default=2014)
    p.add_argument("--max-year", type=int, default=2026)
    p.add_argument("--min-sr", type=float, default=2.0)
    p.add_argument("--max-sr", type=float, default=10.5)
    p.add_argument("--min-objects", type=int, default=48)
    p.add_argument("--no-rosu", action="store_true", help="Use dataset difficultyrating instead of recomputing rosu-pp")
    p.add_argument("--download-workers", type=int, default=4)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=10)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--coord-freq-dim", type=int, default=64)
    p.add_argument("--use-style-cond", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--pack-tokens", type=int, default=12288)
    p.add_argument("--max-docs-per-pack", type=int, default=64)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--grad-acc", type=int, default=4)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--e2e-every", type=int, default=5)
    p.add_argument("--e2e-maps", type=int, default=12)
    p.add_argument("--e2e-candidates", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    pretrain_on_web_shards(build_arg_parser().parse_args())
