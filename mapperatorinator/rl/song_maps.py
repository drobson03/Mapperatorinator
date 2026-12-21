"""Full-song V32 maps from two adapters, for long-clip A/B rating.

Writes <output>/<slug>/<model>.osu for every song and model plus a manifest.json that
`mapperatorinator rl pairs-from-maps` cuts into window-aligned clips.

Example:
  mapperatorinator rl song-maps out/maps \\
    --model v7=experiments/rql-v7-topline-s2/best_sft --model v5=experiments/rql-v5-rosu/best_sft \\
    --song "generated/eidola-niflheimr/audio.mp3|Eidola|Niflheimr"
"""
import argparse
import gc
import re
import shutil
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from mapperatorinator.atomic_io import write_json_atomic
from mapperatorinator.resources import config_dir


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "song"


def parse_song(spec):
    parts = spec.split("|")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"--song must be 'AUDIO|ARTIST|TITLE', got {spec!r}")
    audio, artist, title = parts
    audio = Path(audio).expanduser().resolve()
    if not audio.is_file():
        raise argparse.ArgumentTypeError(f"Audio file not found: {audio}")
    return {"audio": str(audio), "artist": artist, "title": title, "slug": slugify(f"{artist}-{title}")}


def parse_model(spec):
    name, sep, path = spec.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"--model must be NAME=ADAPTER_DIR, got {spec!r}")
    path = Path(path).expanduser().resolve()
    if not (path / "adapter_config.json").is_file():
        raise argparse.ArgumentTypeError(f"No adapter_config.json in {path}")
    return name, str(path)


def build_args(song, lora_path, out_dir, opts, version):
    from mapperatorinator.inference import pipeline

    with initialize_config_dir(config_dir=config_dir("inference"), version_base="1.1"):
        cfg = compose(config_name="v32", overrides=[
            f"audio_path={song['audio']}",
            f"output_path={out_dir}",
            f"lora_path={lora_path}",
            f"difficulty={opts.difficulty}",
            "sr_candidates=1",
            "use_server=false",
            "export_osz=false",
            f"seed={opts.seed}",
            "creator=Mapperatorinator",
        ])
    args = OmegaConf.to_object(cfg)
    args.artist, args.title, args.version = song["artist"], song["title"], version
    pipeline.compile_args(args, verbose=False)
    return args


def generate_song_maps(parser, opts):
    from mapperatorinator.beatmap.metrics import compute_beatmap_metrics, format_beatmap_metrics
    from mapperatorinator.inference import pipeline

    if len(opts.model) != 2:
        parser.error("Pass exactly two --model entries")

    opts.output.mkdir(parents=True, exist_ok=True)
    tmp_root = opts.output / "_tmp"
    songs = opts.song
    models = dict(opts.model)
    for song in songs:
        song["maps"] = {}

    first = build_args(songs[0], next(iter(models.values())), tmp_root, opts, "probe")
    pipeline.setup_inference_environment(first.seed)
    load_kw = dict(
        max_batch_size=first.max_batch_size, use_server=False, precision=first.precision,
        attn_implementation=first.attn_implementation, gamemode=0,
        fast_decoder_loop=first.fast_decoder_loop,
    )
    timing_model, timing_tokenizer = pipeline.load_model_with_server(
        first.model_path, first.train, first.device, auto_select_gamemode_model=False, **load_kw,
    )

    for name, lora_path in models.items():
        args0 = build_args(songs[0], lora_path, tmp_root, opts, name)
        model, tokenizer = pipeline.load_model_with_server(
            args0.model_path, args0.train, args0.device, lora_path=args0.lora_path,
            auto_select_gamemode_model=args0.auto_select_gamemode_model, **load_kw,
        )
        if opts.cache and hasattr(model, "audio_features"):
            model.audio_features.directory = opts.cache
        for song in songs:
            tmp_dir = tmp_root / f"{song['slug']}-{name}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            args = build_args(song, lora_path, tmp_dir, opts, name)
            pipeline.setup_inference_environment(args.seed)
            gen_cfg, bm_cfg = pipeline.get_config(args)
            print(f"\n=== {song['artist']} - {song['title']} [{name}] ===", flush=True)
            osu_text, _ = pipeline.generate(
                args, generation_config=gen_cfg, beatmap_path=args.beatmap_path, beatmap_config=bm_cfg,
                model=model, tokenizer=tokenizer, timing_model=timing_model, timing_tokenizer=timing_tokenizer,
                verbose=False,
            )
            out_path = opts.output / song["slug"] / f"{name}.osu"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(osu_text, encoding="utf-8")
            song["maps"][name] = str(out_path.resolve())
            metrics = compute_beatmap_metrics(content=osu_text, lazer=True)
            print(f"RESULT | {song['slug']} | {name} | n_obj={metrics.n_objects if metrics else 0} | "
                  f"{format_beatmap_metrics(metrics, target_sr=opts.difficulty)}", flush=True)
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    shutil.rmtree(tmp_root, ignore_errors=True)
    manifest = {"version": 1, "difficulty": opts.difficulty, "seed": opts.seed, "models": models, "songs": songs}
    write_json_atomic(opts.output / "manifest.json", manifest)
    print(f"\nWrote {len(songs) * len(models)} map(s) and manifest to {opts.output}", flush=True)
