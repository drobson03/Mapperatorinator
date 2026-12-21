"""Generate full-song V32 maps from two adapters for long-clip A/B rating (RLHF round 2).

Writes <output>/<slug>/<model>.osu for every song and model plus a manifest.json that
`python osuT5/rlhf.py pairs-from-maps <output> <pairs_dir>` cuts into window-aligned clips.

Example:
  nix develop -c python rlhf_song_maps.py out/maps \
    --model v7=experiments/rql-v7-topline-s2/best_sft --model v5=experiments/rql-v5-rosu/best_sft \
    --song "generated/eidola-niflheimr/audio.mp3|Eidola|Niflheimr"
"""
import argparse
import gc
import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import inference as inf
from osuT5.osuT5.rosu_metrics import compute_beatmap_metrics, format_beatmap_metrics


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


def build_args(cfg_dir, song, lora_path, out_dir, opts, version):
    with initialize_config_dir(config_dir=cfg_dir, version_base="1.1"):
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
    inf.compile_args(args, verbose=False)
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=parse_model, action="append", required=True,
                        help="NAME=ADAPTER_DIR (exactly two; the first is the one later training resumes from)")
    parser.add_argument("--song", type=parse_song, action="append", required=True, help="AUDIO|ARTIST|TITLE")
    parser.add_argument("--difficulty", type=float, default=5.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", type=Path, help="Auxiliary feature cache directory")
    opts = parser.parse_args()
    if len(opts.model) != 2:
        parser.error("Pass exactly two --model entries")

    opts.output.mkdir(parents=True, exist_ok=True)
    cfg_dir = str(Path(__file__).resolve().parent / "configs" / "inference")
    songs = opts.song
    models = dict(opts.model)
    for song in songs:
        song["maps"] = {}

    first = build_args(cfg_dir, songs[0], next(iter(models.values())), opts.output / "_tmp", opts, "probe")
    inf.setup_inference_environment(first.seed)
    load_kw = dict(
        max_batch_size=first.max_batch_size, use_server=False, precision=first.precision,
        attn_implementation=first.attn_implementation, gamemode=first.gamemode,
        fast_decoder_loop=first.fast_decoder_loop,
    )
    timing_model, timing_tokenizer = inf.load_model_with_server(
        first.model_path, first.train, first.device, auto_select_gamemode_model=False, **load_kw,
    )

    for name, lora_path in models.items():
        args0 = build_args(cfg_dir, songs[0], lora_path, opts.output / "_tmp", opts, name)
        model, tokenizer = inf.load_model_with_server(
            args0.model_path, args0.train, args0.device, lora_path=args0.lora_path,
            auto_select_gamemode_model=args0.auto_select_gamemode_model, **load_kw,
        )
        if opts.cache and hasattr(model, "audio_features"):
            model.audio_features.directory = opts.cache
        for song in songs:
            tmp_dir = opts.output / "_tmp" / f"{song['slug']}-{name}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            args = build_args(cfg_dir, song, lora_path, tmp_dir, opts, name)
            inf.setup_inference_environment(args.seed)
            gen_cfg, bm_cfg = inf.get_config(args)
            print(f"\n=== {song['artist']} - {song['title']} [{name}] ===", flush=True)
            osu_text, _ = inf.generate(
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
        torch.cuda.empty_cache()

    shutil.rmtree(opts.output / "_tmp", ignore_errors=True)
    manifest = {"version": 1, "difficulty": opts.difficulty, "seed": opts.seed, "models": models, "songs": songs}
    tmp = opts.output / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, opts.output / "manifest.json")
    print(f"\nWrote {len(songs) * len(models)} map(s) and manifest to {opts.output}", flush=True)


if __name__ == "__main__":
    main()
