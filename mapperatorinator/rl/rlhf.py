"""Human-in-the-loop preference tuning: blind A/B pair generation, the local rater UI, and SimPO/DPO training."""
import json
import os
import random
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import torch
from torch.utils.data import DataLoader

from mapperatorinator.atomic_io import atomic_write, write_json_atomic
from mapperatorinator.conditioning.difficulty import load_diff_params_predictor
from mapperatorinator.model.loading import load_model_loaders
from mapperatorinator.rl.audio_clips import extract_hq_audio_segment
from mapperatorinator.rl.checkpoint import append_metrics, checkpoint_aux, load_or_init_model, load_v32, save_adapter
from mapperatorinator.rl.data import (
    apply_data_filters,
    attach_audio_metadata,
    build_dataset,
    collect_eval_windows,
    load_config,
    iter_windows,
    resolve_track_splits,
)
from mapperatorinator.rl.dpo import dpo_step, sample_candidates, segments_logp, sequence_logp
from mapperatorinator.rl.grpo import (
    build_optimizer,
    encode_conditions,
    evaluate_against_base,
    format_eval_table,
    hits,
    map_window,
    reward_breakdown,
    set_cosine_lrs,
)
from mapperatorinator.rl.playfield import decode_playfield
from mapperatorinator.rl.train import format_gates, format_grads
from mapperatorinator.training.setup import setup_args

UI_HTML_PATH = Path(__file__).resolve().parent / "rlhf_ui.html"

def _load_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def _append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")

def load_active_ratings(pairs_dir):
    """Return ordered list of active rating records (after applying any undo entries)."""
    active = []
    by_id = {}
    for entry in _load_jsonl(Path(pairs_dir) / "ratings.jsonl"):
        if entry.get("action") == "undo":
            if active:
                removed = active.pop()
                by_id.pop(removed["id"], None)
            continue
        pair_id = entry.get("id")
        if not pair_id:
            continue
        if pair_id in by_id:
            active = [r for r in active if r["id"] != pair_id]
        active.append(entry)
        by_id[pair_id] = entry
    return active, by_id

def _pair_time_bounds(objects_list):
    starts = [o["ms"] for objs in objects_list for o in objs]
    ends = [o["end_ms"] for objs in objects_list for o in objs]
    if not starts:
        return 0, 4000
    return min(starts), max(ends)

def generate_pairs(opts):
    if opts.lazer:
        from mapperatorinator.dataset.lazer import index_lazer
        opts.dataset = index_lazer(opts.dataset, refresh=False)
        print(f"Lazer metadata: {opts.dataset}", flush=True)

    if not (opts.dataset / "metadata.parquet").is_file():
        raise SystemExit(f"Expected metadata.parquet in {opts.dataset}")
    if opts.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("No CUDA device available")
    if opts.output.exists() and any(opts.output.iterdir()) and not opts.append:
        raise SystemExit(f"Output directory already exists and is non-empty: {opts.output} (pass --append to add more pairs)")

    names = checkpoint_aux(opts, opts.resume)

    train_end, _, _ = resolve_track_splits(
        opts.dataset,
        train_tracks=opts.tracks,
        eval_tracks=0,
        eval_start=None,
        eval_only=False,
    )
    args = load_config(
        opts.dataset,
        train_end,
        opts.device,
        seed=opts.seed,
        cycle_length=opts.cycle_length,
    )
    apply_data_filters(args, opts, opts.dataset)
    setup_args(args)
    features, tokenizer, base = load_v32(args, opts, names)

    if opts.resume is not None:
        model, names, _ = load_or_init_model(
            base,
            args,
            names=names,
            decoder_only=True,
            device=opts.device,
            resume=opts.resume,
        )
    else:
        model = base.eval()

    dataset = attach_audio_metadata(build_dataset(args, tokenizer))

    existing_pairs = _load_jsonl(opts.output / "pairs.jsonl") if opts.append else []
    next_idx = len(existing_pairs)
    skip_windows = opts.skip_windows

    opts.output.mkdir(parents=True, exist_ok=True)
    (opts.output / "audio").mkdir(exist_ok=True)
    (opts.output / "tensors").mkdir(exist_ok=True)

    manifest = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "resume": str(opts.resume.resolve()) if opts.resume else None,
        "aux": list(names),
        "tokens": opts.tokens,
        "temperature": opts.temperature,
        "top_p": opts.top_p,
        "tracks": train_end,
        "seed": args.seed,
    }
    write_json_atomic(opts.output / "manifest.json", manifest)

    generator = torch.Generator(device=opts.device).manual_seed(args.seed + next_idx * 97)
    rng = random.Random(args.seed + next_idx * 131)

    generated = 0
    seen_usable = 0
    windows = iter_windows(DataLoader(dataset, batch_size=1), tokenizer, args.data, opts.tokens,
                           min_hits=opts.min_hits)
    with torch.no_grad():
        for batch, prefix, raw_conditions, target, reference_hits in windows:
            if seen_usable < skip_windows:
                seen_usable += 1
                continue
            seen_usable += 1

            prefix_dev = prefix.to(opts.device)
            cond_dev = {k: (v.to(opts.device) if isinstance(v, torch.Tensor) else v) for k, v in raw_conditions.items()}
            model_cond = encode_conditions(base.get_encoder(), cond_dev, features if names else None)

            draws = sample_candidates(
                model,
                prefix_dev,
                model_cond,
                tokenizer,
                count=2,
                length=opts.tokens,
                temperature=opts.temperature,
                top_p=opts.top_p,
                generator=generator,
            )
            a_ids, b_ids = draws[0], draws[1]
            if a_ids.tolist() == b_ids.tolist():
                continue

            objs_a, err_a = decode_playfield(a_ids.tolist(), tokenizer, args.data)
            objs_b, err_b = decode_playfield(b_ids.tolist(), tokenizer, args.data)
            if len(objs_a) < opts.min_hits or len(objs_b) < opts.min_hits:
                continue
            objs_ref, _ = decode_playfield(target, tokenizer, args.data)

            sum_a, mean_a = sequence_logp(model, prefix_dev, model_cond, a_ids, tokenizer.pad_id)
            sum_b, mean_b = sequence_logp(model, prefix_dev, model_cond, b_ids, tokenizer.pad_id)

            hits_a, h_err_a = hits(a_ids.tolist(), tokenizer, args.data)
            hits_b, h_err_b = hits(b_ids.tolist(), tokenizer, args.data)
            rew_a = reward_breakdown(hits_a, h_err_a, reference_hits)
            rew_b = reward_breakdown(hits_b, h_err_b, reference_hits)

            pair_id = f"{next_idx + generated + 1:04d}"
            min_ms, max_ms = _pair_time_bounds([objs_a, objs_b])
            clip_start = max(0, min_ms - 600)
            clip_end = max_ms + 700
            src_audio = batch["audio_path"][0] if "audio_path" in batch else None
            win_start_ms = float(batch["window_start_ms"][0].item()) if "window_start_ms" in batch else 0.0
            audio_speed = float(batch["audio_speed"][0].item()) if "audio_speed" in batch else 1.0
            song_title = batch["song_title"][0] if "song_title" in batch else ""
            actual_start_ms, duration_ms = extract_hq_audio_segment(
                opts.output / "audio" / f"{pair_id}.wav",
                src_audio,
                start_ms=win_start_ms + clip_start,
                end_ms=win_start_ms + clip_end,
                speed=audio_speed,
                fallback_wave=raw_conditions["frames"][0],
                fallback_sample_rate=args.model.spectrogram.sample_rate,
                fallback_start_ms=clip_start,
                fallback_end_ms=clip_end,
            )

            tensor_payload = {
                "prefix": prefix.cpu(),
                "actions_a": a_ids.cpu(),
                "actions_b": b_ids.cpu(),
                "conditions": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in raw_conditions.items()},
                "ref_sum_logp_a": float(sum_a.item()),
                "ref_mean_logp_a": float(mean_a.item()),
                "ref_sum_logp_b": float(sum_b.item()),
                "ref_mean_logp_b": float(mean_b.item()),
            }
            atomic_write(opts.output / "tensors" / f"{pair_id}.pt", lambda temp: torch.save(tensor_payload, temp))

            diff_val = float(raw_conditions["difficulty"][0].item()) if "difficulty" in raw_conditions else 5.0
            record = {
                "id": pair_id,
                "swapped": bool(rng.getrandbits(1)),
                "difficulty": round(diff_val, 2),
                "song_title": song_title,
                "audio_start_ms": round(actual_start_ms, 1),
                "audio_duration_ms": round(duration_ms, 1),
                "objects_a": objs_a,
                "objects_b": objs_b,
                "objects_ref": objs_ref,
                "errors_a": err_a,
                "errors_b": err_b,
                "auto_reward_a": round(rew_a["total"], 4),
                "auto_reward_b": round(rew_b["total"], 4),
                "len_a": int(len(a_ids)),
                "len_b": int(len(b_ids)),
            }
            _append_jsonl(opts.output / "pairs.jsonl", record)
            generated += 1
            print(
                f"Generated pair {pair_id} ({generated}/{opts.count}) "
                f"diff={diff_val:.2f}* objs={len(objs_a)} vs {len(objs_b)} "
                f"auto_rew={rew_a['total']:.3f} vs {rew_b['total']:.3f}",
                flush=True,
            )
            if generated >= opts.count:
                break

    if not generated:
        raise SystemExit("No usable A/B pairs generated")
    print(f"Saved {generated} pair(s) to {opts.output}", flush=True)

def write_single_map_dataset(root, beatmap_path, audio_path, *, star_rating):
    """Write a one-beatmap MMRS-style metadata.parquet pointing at absolute .osu/audio paths."""
    import pandas as pd

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(
        BeatmapSetId=1,
        Id=-1,
        BeatmapSetFolder="",
        BeatmapFile=str(Path(beatmap_path).resolve()),
        AudioFile=str(Path(audio_path).resolve()),
        ModeInt=0,
        Ranked=1,
        UserId=-1,
        SubmittedDate=pd.Timestamp("2026-01-01"),
        DifficultyRating=float(star_rating),
        StarRating=[float(star_rating)] * 7,
    )]).to_parquet(root / "metadata.parquet")
    return root


def map_windows_from_beatmap(dataset_root, tokenizer, device, seed):
    """Tokenize a full beatmap through the training pipeline: {window_start_ms: window dict}."""
    args = load_config(Path(dataset_root), 1, device, eval_start=0, eval_end=1, seed=seed)
    args.data.dt_augment_prob = 0
    setup_args(args)
    dataset = attach_audio_metadata(build_dataset(args, tokenizer, test=True))
    windows = {}
    for batch in DataLoader(dataset, batch_size=1):
        start_ms = int(round(float(batch["window_start_ms"][0].item())))
        frames = batch["frames"]
        length_ms = frames.shape[-1] * 1000.0 / args.model.spectrogram.sample_rate
        window = map_window(batch, tokenizer, 10 ** 6)
        if window is None:
            windows[start_ms] = {"start_ms": start_ms, "length_ms": length_ms, "frames": frames[0]}
            continue
        prefix, raw_conditions, target = window
        objects, _ = decode_playfield(target, tokenizer, args.data)
        for obj in objects:
            obj["ms"] += start_ms
            obj["end_ms"] += start_ms
        windows[start_ms] = {
            "start_ms": start_ms,
            "length_ms": length_ms,
            "frames": frames[0],
            "prefix": prefix.cpu(),
            "conditions": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in raw_conditions.items()},
            "actions": torch.tensor(target, dtype=torch.long),
            "objects": objects,
        }
    return windows, args


def pairs_from_maps(opts):
    """Cut full-song maps from two models (`rl song-maps` output) into long, window-aligned blind A/B clips."""
    manifest = json.loads((opts.maps_dir / "manifest.json").read_text(encoding="utf-8"))
    model_names = list(manifest["models"])
    if len(model_names) != 2:
        raise SystemExit(f"Expected exactly 2 models in {opts.maps_dir / 'manifest.json'}, found {model_names}")
    if opts.output.exists() and any(opts.output.iterdir()):
        raise SystemExit(f"Output directory already exists and is non-empty: {opts.output}")
    opts.output.mkdir(parents=True, exist_ok=True)
    (opts.output / "audio").mkdir(exist_ok=True)
    (opts.output / "tensors").mkdir(exist_ok=True)

    probe_args = load_config(Path("."), 1, opts.device, seed=opts.seed)
    setup_args(probe_args)
    _, tokenizer_loader = load_model_loaders(
        probe_args.pretrained_path, probe_args, device=torch.device(opts.device),
        attn_implementation="sdpa", gamemode=0,
    )
    tokenizer = tokenizer_loader()
    rng = random.Random(opts.seed)
    difficulty = float(manifest.get("difficulty", 5.5))
    name_a, name_b = model_names

    write_json_atomic(opts.output / "manifest.json", {
        "version": 2,
        "kind": "song_maps",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "resume": manifest["models"][opts.resume_model or name_a],
        "models": manifest["models"],
        "maps_dir": str(opts.maps_dir.resolve()),
        "windows_per_clip": opts.windows_per_clip,
        "difficulty": difficulty,
    })

    def pack(windows):
        return [
            {"window": w["start_ms"], "prefix": w["prefix"], "conditions": w["conditions"], "actions": w["actions"]}
            for w in windows
        ]

    count = 0
    for song in manifest["songs"]:
        per_model = {}
        for name in (name_a, name_b):
            ds_root = write_single_map_dataset(
                opts.output / "_datasets" / f"{song['slug']}-{name}",
                song["maps"][name], song["audio"], star_rating=difficulty,
            )
            per_model[name], data_args = map_windows_from_beatmap(ds_root, tokenizer, opts.device, opts.seed)
        starts = sorted(set(per_model[name_a]) & set(per_model[name_b]))
        made = 0
        for i in range(0, len(starts), opts.windows_per_clip):
            group = starts[i:i + opts.windows_per_clip]
            wa = [per_model[name_a][s] for s in group]
            wb = [per_model[name_b][s] for s in group]
            seg_a = [w for w in wa if "actions" in w]
            seg_b = [w for w in wb if "actions" in w]
            objs_a = [o for w in seg_a for o in w["objects"]]
            objs_b = [o for w in seg_b for o in w["objects"]]
            if len(objs_a) < opts.min_objects or len(objs_b) < opts.min_objects:
                continue
            count += 1
            made += 1
            pair_id = f"{count:04d}"
            clip_start = group[0]
            clip_end = group[-1] + wa[-1]["length_ms"]
            _, duration_ms = extract_hq_audio_segment(
                opts.output / "audio" / f"{pair_id}.wav",
                song["audio"],
                start_ms=clip_start,
                end_ms=clip_end,
                fallback_wave=torch.cat([w["frames"] for w in wa]),
                fallback_sample_rate=data_args.model.spectrogram.sample_rate,
                fallback_start_ms=0,
            )
            tensor_path = opts.output / "tensors" / f"{pair_id}.pt"
            with TemporaryDirectory(dir=tensor_path.parent) as tmp:
                temp = Path(tmp) / tensor_path.name
                torch.save({"segments_a": pack(seg_a), "segments_b": pack(seg_b)}, temp)
                os.replace(temp, tensor_path)
            _append_jsonl(opts.output / "pairs.jsonl", {
                "id": pair_id,
                "swapped": bool(rng.getrandbits(1)),
                "difficulty": round(difficulty, 2),
                "song_title": f"{song['artist']} - {song['title']}",
                "audio_start_ms": float(clip_start),
                "audio_duration_ms": round(duration_ms, 1),
                "objects_a": objs_a,
                "objects_b": objs_b,
                "objects_ref": [],
                "model_a": name_a,
                "model_b": name_b,
                "song": song["slug"],
                "clip_ms": [clip_start, round(clip_end, 1)],
                "len_a": int(sum(w["actions"].numel() for w in seg_a)),
                "len_b": int(sum(w["actions"].numel() for w in seg_b)),
            })
            print(
                f"Pair {pair_id}: {song['artist']} - {song['title']} "
                f"[{clip_start / 1000:.1f}s-{clip_end / 1000:.1f}s] objs={len(objs_a)} vs {len(objs_b)}",
                flush=True,
            )
        print(f"{song['slug']}: {made} clip pair(s)", flush=True)
    if not count:
        raise SystemExit("No usable clip pairs produced")
    print(f"Saved {count} long-clip pair(s) to {opts.output}", flush=True)


def make_rater_handler(pairs_dir):
    pairs_dir = Path(pairs_dir)
    pairs = _load_jsonl(pairs_dir / "pairs.jsonl")
    pair_map = {p["id"]: p for p in pairs}
    ui_bytes = UI_HTML_PATH.read_bytes()

    def build_stats():
        active, by_id = load_active_ratings(pairs_dir)
        dpo_pairs = sum(1 for r in active if r.get("winner") in ("a", "b"))
        return {
            "total": len(pairs),
            "rated": len(by_id),
            "dpo_pairs": dpo_pairs,
        }, by_id

    def serialize_for_ui(pair):
        swapped = bool(pair.get("swapped", False))
        return {
            "id": pair["id"],
            "difficulty": pair.get("difficulty", 5.0),
            "song_title": pair.get("song_title", ""),
            "audio_start_ms": pair.get("audio_start_ms", 0.0),
            "audio_duration_ms": pair.get("audio_duration_ms", 4000.0),
            "objects_a": pair["objects_b"] if swapped else pair["objects_a"],
            "objects_b": pair["objects_a"] if swapped else pair["objects_b"],
            "objects_ref": pair.get("objects_ref", []),
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_audio(self, data):
            """Serve WAV bytes, honouring a single `Range: bytes=` request for browser seeking."""
            total_len = len(data)
            headers = {"Content-Type": "audio/wav", "Accept-Ranges": "bytes"}
            status = 200
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[len("bytes="):].split(",", 1)[0].strip()
                start_s, _, end_s = spec.partition("-")
                try:
                    start = int(start_s) if start_s else max(0, total_len - int(end_s))
                    end = int(end_s) if (start_s and end_s) else total_len - 1
                except ValueError:
                    self.send_error(416)
                    return
                end = min(end, total_len - 1)
                if start < 0 or start > end or start >= total_len:
                    self.send_error(416)
                    return
                data = data[start:end + 1]
                status = 206
                headers["Content-Range"] = f"bytes {start}-{end}/{total_len}"
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            req_path = urlsplit(self.path).path
            if req_path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(ui_bytes)))
                self.end_headers()
                self.wfile.write(ui_bytes)
                return
            if req_path == "/api/next":
                stats, by_id = build_stats()
                nxt = next((p for p in pairs if p["id"] not in by_id), None)
                self._send_json({"stats": stats, "pair": serialize_for_ui(nxt) if nxt else None})
                return
            if req_path.startswith("/audio/"):
                name = Path(unquote(req_path[len("/audio/"):])).name
                audio_path = pairs_dir / "audio" / name
                if not audio_path.is_file():
                    self.send_error(404)
                    return
                self._send_audio(audio_path.read_bytes())
                return
            self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/api/rate":
                payload = json.loads(raw.decode("utf-8"))
                pair_id = payload.get("id")
                choice = payload.get("choice")
                if pair_id not in pair_map or choice not in ("A", "B", "tie", "skip"):
                    self._send_json({"error": "invalid vote"}, status=400)
                    return
                pair = pair_map[pair_id]
                swapped = bool(pair.get("swapped", False))
                if choice == "A":
                    winner = "b" if swapped else "a"
                elif choice == "B":
                    winner = "a" if swapped else "b"
                else:
                    winner = choice
                self._record({"id": pair_id, "ui_choice": choice, "winner": winner})
                return
            if self.path == "/api/undo":
                self._record({"action": "undo"})
                return
            self.send_error(404)

        def _record(self, entry):
            _append_jsonl(pairs_dir / "ratings.jsonl", {**entry, "timestamp": datetime.now(timezone.utc).isoformat()})
            stats, _ = build_stats()
            self._send_json({"ok": True, "stats": stats})

    return Handler

def serve_rater(opts):
    pairs_dir = opts.pairs_dir
    if not (pairs_dir / "pairs.jsonl").is_file():
        raise SystemExit(f"Missing pairs.jsonl in {pairs_dir}")
    handler = make_rater_handler(pairs_dir)
    server = ThreadingHTTPServer((opts.host, opts.port), handler)
    url = f"http://{opts.host}:{opts.port}/"
    active, _ = load_active_ratings(pairs_dir)
    total = len(_load_jsonl(pairs_dir / "pairs.jsonl"))
    print(f"RLHF A/B rater serving {total} pair(s) ({len(active)} already rated) at {url}", flush=True)
    print("Press Ctrl+C to stop (ratings save immediately after every vote).", flush=True)
    if opts.open:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped RLHF rater.", flush=True)
    finally:
        server.server_close()

def train_dpo(opts):
    pairs_dirs = [Path(p) for p in opts.pairs_dirs]
    manifest_path = pairs_dirs[0] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    resume = opts.resume
    if resume is None and manifest.get("resume"):
        resume = Path(manifest["resume"])
    if resume is not None and not (resume / "adapter_config.json").is_file():
        raise SystemExit(f"Expected adapter_config.json inside --resume directory: {resume}")

    if opts.output.exists() and (resume is None or opts.output.resolve() != resume.resolve()):
        raise SystemExit(f"Output directory already exists: {opts.output}")
    if opts.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("No CUDA device available")

    usable_ratings = []
    for pairs_dir in pairs_dirs:
        active, _ = load_active_ratings(pairs_dir)
        rated = [(pairs_dir, r) for r in active if r.get("winner") in ("a", "b")]
        print(f"Loaded {len(rated)} A/B preference pair(s) from {pairs_dir}", flush=True)
        usable_ratings.extend(rated)
    if not usable_ratings:
        raise SystemExit("No A/B preference ratings found in " + ", ".join(str(p / "ratings.jsonl") for p in pairs_dirs))
    print(
        f"Preference objective: {opts.loss} (beta={opts.beta}"
        + (f", gamma={opts.gamma}" if opts.loss == "simpo" else "")
        + f", label_smoothing={opts.label_smoothing}, nll_weight={opts.nll_weight})",
        flush=True,
    )

    names = checkpoint_aux(opts, resume)

    eval_dataset_path = None
    eval_start = eval_end = 0
    if opts.eval_tracks > 0:
        if opts.dataset is None:
            raise SystemExit("--eval-tracks requires --dataset (with optional --lazer)")
        eval_dataset_path = opts.dataset
        if opts.lazer:
            from mapperatorinator.dataset.lazer import index_lazer
            eval_dataset_path = index_lazer(eval_dataset_path, refresh=False)
        _, eval_start, eval_end = resolve_track_splits(
            eval_dataset_path,
            train_tracks=1,
            eval_tracks=opts.eval_tracks,
            eval_start=opts.eval_start if opts.eval_start is not None else 0,
            eval_only=True,
        )

    args = load_config(
        eval_dataset_path or Path("."),
        1,
        opts.device,
        eval_start=eval_start,
        eval_end=eval_end,
        seed=opts.seed,
    )
    apply_data_filters(args, opts, eval_dataset_path)
    setup_args(args)
    features, tokenizer, base = load_v32(args, opts, names)
    model, names, _ = load_or_init_model(
        base,
        args,
        names=names,
        decoder_only=True,
        device=opts.device,
        resume=resume,
    )

    # Pre-encode all rated pairs once through frozen V32 encoder + auxiliary features, and score
    # chosen/rejected under the starting policy so the DPO reference is always the model being
    # tuned (pairs sampled by an older adapter stay valid; SimPO only uses these for drift stats).
    def encode(raw_conditions):
        cond_dev = {k: (v.to(opts.device) if isinstance(v, torch.Tensor) else v) for k, v in raw_conditions.items()}
        return encode_conditions(base.get_encoder(), cond_dev, features if names else None)

    prepared = []
    use_mean = opts.length_normalize or opts.loss == "simpo"
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for pairs_dir, rating in usable_ratings:
            pair_id = rating["id"]
            tensor_path = pairs_dir / "tensors" / f"{pair_id}.pt"
            if not tensor_path.is_file():
                continue
            payload = torch.load(tensor_path, map_location="cpu", weights_only=False)
            winner = rating["winner"]
            entry = {"id": f"{pairs_dir.name}/{pair_id}"}
            if "segments_a" in payload:
                # Long clip: several model windows per side, each map with its own prefix.
                encoded_windows = {}

                def to_segments(raw_segments):
                    out = []
                    for seg in raw_segments:
                        dp = seg["conditions"].get("diff_params")
                        key = (
                            int(seg.get("window", len(encoded_windows))),
                            tuple(round(float(x), 4) for x in dp.flatten().tolist()) if dp is not None else None,
                        )
                        if key not in encoded_windows:
                            encoded_windows[key] = encode(seg["conditions"])
                        out.append({
                            "prefix": seg["prefix"].to(opts.device),
                            "conditions": encoded_windows[key],
                            "actions": seg["actions"].to(opts.device),
                        })
                    return out

                seg_a = to_segments(payload["segments_a"])
                seg_b = to_segments(payload["segments_b"])
                chosen_segs, rejected_segs = (seg_a, seg_b) if winner == "a" else (seg_b, seg_a)
                sum_w, mean_w = segments_logp(model, chosen_segs, tokenizer.pad_id)
                sum_l, mean_l = segments_logp(model, rejected_segs, tokenizer.pad_id)
                entry.update(chosen_segments=chosen_segs, rejected_segments=rejected_segs)
            else:
                model_cond = encode(payload["conditions"])
                actions_a = payload["actions_a"].to(opts.device)
                actions_b = payload["actions_b"].to(opts.device)
                prefix_dev = payload["prefix"].to(opts.device)
                chosen, rejected = (actions_a, actions_b) if winner == "a" else (actions_b, actions_a)
                sum_w, mean_w = sequence_logp(model, prefix_dev, model_cond, chosen, tokenizer.pad_id)
                sum_l, mean_l = sequence_logp(model, prefix_dev, model_cond, rejected, tokenizer.pad_id)
                entry.update(prefix=prefix_dev, conditions=model_cond, chosen=chosen, rejected=rejected)
            entry["ref_chosen_logp"] = float((mean_w if use_mean else sum_w).item())
            entry["ref_rejected_logp"] = float((mean_l if use_mean else sum_l).item())
            prepared.append(entry)
    model.train(was_training)

    if not prepared:
        raise SystemExit("No tensor files found for rated pairs")
    start_acc = mean(float(p["ref_chosen_logp"] > p["ref_rejected_logp"]) for p in prepared)
    start_gap = mean(p["ref_chosen_logp"] - p["ref_rejected_logp"] for p in prepared)
    print(
        f"Starting policy already prefers the human-chosen map in {start_acc*100:.1f}% of {len(prepared)} pair(s) "
        f"(mean {'per-token ' if use_mean else ''}logp gap {start_gap:+.4f})",
        flush=True,
    )

    eval_windows = None
    if eval_end > eval_start:
        eval_dataset = build_dataset(args, tokenizer, test=True)
        eval_windows = collect_eval_windows(
            eval_dataset,
            tokenizer,
            args,
            max_windows=opts.eval_windows,
            tokens=opts.eval_tokens,
            device=opts.device,
            base_encoder=base.get_encoder(),
            features=features if names else None,
        )
        print(f"Prepared {len(eval_windows)} held-out eval window(s) from tracks [{eval_start}, {eval_end})", flush=True)

    pending_metrics = []

    def run_eval(label):
        if not eval_windows:
            return None
        results = evaluate_against_base(
            model, eval_windows, tokenizer, args.data,
            samples_per_window=opts.eval_samples, seed=args.seed,
            ablate=bool(names) or hasattr(model, "diff_cond"),
        )
        print(f"\nHeld-out eval ({label}):\n{format_eval_table(results)}\n", flush=True)
        pending_metrics.append({"type": "eval", "phase": "dpo", "label": label, "results": results})
        return results

    if eval_windows:
        run_eval("before_dpo")

    optimizer = build_optimizer(model, lr=opts.lr, proj_lr=opts.proj_lr, gate_lr=opts.gate_lr)
    base_lrs = [[g["lr"] for g in optimizer.param_groups]]
    steps_per_epoch = max(1, (len(prepared) + opts.grad_accum - 1) // opts.grad_accum)
    total_steps = steps_per_epoch * opts.epochs
    rng = random.Random(args.seed)

    step = 0
    for epoch in range(1, opts.epochs + 1):
        order = list(prepared)
        rng.shuffle(order)
        epoch_losses = []
        epoch_accs = []
        epoch_margins = []
        for start in range(0, len(order), opts.grad_accum):
            batch_pairs = order[start:start + opts.grad_accum]
            set_cosine_lrs([optimizer], base_lrs, step, total_steps)
            metrics = dpo_step(
                model,
                optimizer,
                batch_pairs,
                tokenizer.pad_id,
                beta=opts.beta,
                label_smoothing=opts.label_smoothing,
                length_normalize=opts.length_normalize,
                loss_type=opts.loss,
                gamma=opts.gamma,
                nll_weight=opts.nll_weight,
            )
            step += 1
            epoch_losses.append(metrics.loss)
            epoch_accs.append(metrics.accuracy)
            epoch_margins.append(metrics.margin)
            pending_metrics.append({"type": "dpo", "epoch": epoch, "step": step, **metrics.to_dict()})
            print(" ".join([
                f"dpo epoch={epoch}/{opts.epochs} step={step}/{total_steps}",
                f"loss={metrics.loss:.4f} acc={metrics.accuracy*100:.0f}% margin={metrics.margin:+.4f}",
                f"nll_w={metrics.nll_chosen:.4f} drift={metrics.kl_chosen:.4f}/{metrics.kl_rejected:.4f}",
                format_grads(metrics),
                *format_gates(metrics),
            ]), flush=True)
        print(
            f"Epoch {epoch} summary: loss={mean(epoch_losses):.4f} "
            f"acc={mean(epoch_accs)*100:.1f}% margin={mean(epoch_margins):+.4f}",
            flush=True,
        )

    if eval_windows:
        run_eval("after_dpo")

    predictor = load_diff_params_predictor(resume, device="cpu") if resume is not None else None
    save_adapter(opts.output, model, args, names=names, diff_params_predictor=predictor)
    append_metrics(opts.output, pending_metrics)
    print(f"Saved {opts.loss.upper()}-trained adapter from {len(prepared)} preference pair(s) to {opts.output}", flush=True)
