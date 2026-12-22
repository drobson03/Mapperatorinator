"""`mapperatorinator rl`: LoRA fine-tuning of V32 on MAP continuations (SFT/GRPO), evaluation, ablations,
and human preference tuning (A/B pairs, rater UI, SimPO/DPO).

    rl index    LAZER_ROOT                 refresh the osu!lazer library index (+ rosu-pp metrics)
    rl features DATASET --aux .. --cache   precompute auxiliary audio features without loading V32
    rl train    DATASET OUTPUT             SFT warm-up and/or GRPO into a LoRA adapter
    rl ablate   DATASET OUTPUT             train and compare auxiliary-encoder variants on held-out tracks
    rl eval     DATASET [--resume ADAPTER] held-out evaluation of an adapter (or stock V32)
    rl pairs    DATASET OUTPUT             sample blind A/B pairs with synced audio clips
    rl song-maps OUTPUT --model .. --song ..  full-song maps from two adapters for long-clip rating
    rl pairs-from-maps MAPS OUTPUT         cut song-maps output into window-aligned A/B clips
    rl rate     PAIRS                      local A/B rater UI
    rl dpo      PAIRS.. OUTPUT             SimPO (default) or DPO on one or more rated pair directories
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mapperatorinator.atomic_io import write_json_atomic
from mapperatorinator.conditioning.auxiliary import SONG_SOURCES, SOURCES, Features
from mapperatorinator.conditioning.difficulty import has_diff_cond, load_diff_params_predictor, train_diff_params_predictor
from mapperatorinator.model.loading import load_model_loaders
from mapperatorinator.rl import rlhf, song_maps
from mapperatorinator.rl.checkpoint import (
    ABLATION_VARIANTS,
    aux_names,
    load_or_init_model,
    resolve_aux,
    unwrap_base_model,
    variant_aux,
)
from mapperatorinator.rl.data import (
    apply_data_filters,
    build_dataset,
    collect_eval_windows,
    collect_rest_probe,
    load_config,
    filter_eval_windows,
    iter_windows,
    print_lazer_index_summary,
    resolve_track_splits,
)
from mapperatorinator.rl.grpo import evaluate_against_base, format_eval_table
from mapperatorinator.rl.train import run_training
from mapperatorinator.training.setup import setup_args


# --- argument groups --------------------------------------------------------------------------------------------

def add_data_args(p, *, tracks=10, cycle_length=16, splits=True):
    p.add_argument("dataset", type=Path, help="Local MMRS dataset, or osu!lazer root with --lazer")
    p.add_argument("--lazer", action="store_true", help="Read a closed osu!lazer library")
    p.add_argument(
        "--ranked-statuses",
        default=None,
        help="Comma-separated osu! statuses (e.g. 1,2,3,4 or ranked,qualified,loved, or 'all'; --lazer defaults to 1,2,3,4)",
    )
    p.add_argument(
        "--dt-augment",
        type=float,
        default=None,
        help="Override speed augmentation probability (--lazer defaults to 0 so feature caches stay warm)",
    )
    if splits:
        p.add_argument("--tracks", type=int, default=tracks, help="Exclusive training track index")
        p.add_argument("--cycle-length", type=int, default=cycle_length, help="Interleaved tracks per pass (1 = sequential)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--seed", type=int, default=None, help="Random seed override")


def add_feature_args(p, *, aux=True):
    if aux:
        p.add_argument(
            "--aux",
            default=None,
            help="Frozen auxiliary audio encoders (parakeet, muscriptor, stems, both, all, or comma-separated)",
        )
    p.add_argument("--cache", type=Path, help="Directory for per-window auxiliary feature tensors")
    p.add_argument("--cached-only", action="store_true", help="Fail on cache miss instead of loading encoders")


def add_adapter_args(p):
    p.add_argument("--resume", type=Path, help="Adapter directory to continue (in place when equal to OUTPUT)")
    p.add_argument("--decoder-only", action="store_true", help="Freeze the V32 encoder (LoRA on decoder attention only)")
    p.add_argument("--diff-cond", action="store_true", help="Attach zero-init gated (CS, AR, OD, HP, SV) conditioning")
    p.add_argument(
        "--train-diff-params",
        action="store_true",
        help="Train an audio+SR -> (CS, AR, OD, HP, SV) predictor and save it into the adapter directory",
    )


def add_architecture_args(p):
    p.add_argument("--fusion-mlp", action="store_true", help="2-layer GELU MLP projections inside tanh(gate) fusion")
    p.add_argument(
        "--fusion-temporal",
        action="store_true",
        help="Per-frame dynamic gating + Conformer-style temporal mixer on top of MLP fusion (upgrades --resume in place)",
    )
    p.add_argument(
        "--lora-scope",
        choices=["attn", "decoder_all"],
        default="attn",
        help="LoRA targets (attn: decoder attention; decoder_all: decoder attention + FFN fc1/fc2)",
    )


def add_training_args(p):
    p.add_argument(
        "--windows-per-map",
        type=int,
        default=0,
        help="Cap random windows sampled per beatmap per pass (0 = all; use 1-2 to cover full libraries)",
    )
    p.add_argument("--steps", type=int, default=10, help="GRPO groups to run in this invocation, including ties")
    p.add_argument("--group", type=int, default=4, help="Sampled candidates per GRPO group")
    p.add_argument("--tokens", type=int, default=96, help="MAP tokens per window")
    p.add_argument("--epochs", type=int, default=2, help="Policy updates per rollout group")
    p.add_argument("--lr", type=float, default=1e-5, help="V32 LoRA learning rate")
    p.add_argument("--proj-lr", type=float, default=1e-4, help="Fusion projection learning rate")
    p.add_argument("--gate-lr", type=float, default=1e-3, help="Fusion gate learning rate")
    p.add_argument("--beta", type=float, default=.04, help="KL penalty")
    p.add_argument("--temperature", type=float, default=0.9, help="Rollout/eval sampling temperature (matches v32.yaml)")
    p.add_argument("--top-p", type=float, default=0.9, help="Rollout/eval nucleus sampling top-p (matches v32.yaml)")
    p.add_argument(
        "--kl-anchor",
        choices=["auto", "sft", "base"],
        default="auto",
        help="GRPO KL reference policy (auto: SFT/resumed snapshot when available, else base V32)",
    )
    p.add_argument("--sft-steps", type=int, default=0, help="Supervised warm-up optimizer steps before GRPO")
    p.add_argument("--sft-accum", type=int, default=4, help="Usable windows accumulated per SFT optimizer step")
    p.add_argument(
        "--sft-target",
        choices=["fusion", "all"],
        default="fusion",
        help="Parameters trained during SFT warm-up (fusion only, or LoRA + fusion)",
    )
    p.add_argument(
        "--sft-optim",
        choices=["adamw", "muon"],
        default="adamw",
        help="Optimizer for SFT warm-up (muon applies torch.optim.Muon to 2D matrices)",
    )
    p.add_argument("--sft-lr", type=float, default=5e-5, help="LoRA learning rate during SFT (--sft-target all)")
    p.add_argument("--sft-proj-lr", type=float, default=3e-4, help="Fusion projection learning rate during SFT")
    p.add_argument("--sft-gate-lr", type=float, default=1e-3, help="Fusion gate learning rate during SFT")
    p.add_argument("--sft-eval-every", type=int, default=0, help="Held-out eval every N SFT steps (0 = end only)")
    p.add_argument(
        "--sft-rests",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train on rest windows (breaks, intros, outros: <2 human objects) at their natural rate "
             "so the model learns where to leave the map empty",
    )
    p.add_argument(
        "--sft-map-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask TIMING and empty SV tokens during SFT so gradient capacity focuses on MAP tokens",
    )
    p.add_argument(
        "--sft-rhythm-weight",
        type=float,
        default=1.0,
        help="Loss weight on TIME_SHIFT tokens during SFT (1.0 = unweighted)",
    )
    p.add_argument(
        "--sft-lookback",
        type=float,
        default=0.5,
        help="Lookback window fraction during SFT (0.5 matches inference; 50%% of windows still start at 0)",
    )
    p.add_argument(
        "--sft-timing-jitter",
        type=int,
        default=1,
        help="Per-token random TIME_SHIFT jitter (+/- ticks of 10 ms) on SFT decoder inputs to prevent drift",
    )
    p.add_argument(
        "--sft-soft-targets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use distance-aware local soft targets for TIME_SHIFT (+/-10 ms) and POS (4-connected grid neighbors) during SFT",
    )
    p.add_argument("--rate", action="store_true", help="Blend manual ratings with automatic rewards")
    p.add_argument("--skip-groups", type=int, default=None, help="Usable windows to skip before training")
    p.add_argument("--save-every", type=int, default=0, help="Save checkpoint every N groups (0 = end only)")


def add_eval_args(p, *, tracks=0, every=True, samples=True):
    p.add_argument("--eval-tracks", type=int, default=tracks, help="Number of held-out tracks to evaluate")
    p.add_argument("--eval-start", type=int, default=None, help="Held-out start track index (default: after training tracks)")
    p.add_argument("--eval-windows", type=int, default=16, help="Held-out map windows to evaluate")
    if samples:
        p.add_argument("--eval-samples", type=int, default=2, help="Sampled continuations per held-out window")
    if every:
        p.add_argument("--eval-every", type=int, default=0, help="Held-out eval every N groups (0 = end only)")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="mapperatorinator rl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("index", help="Refresh the osu!lazer library index")
    p.add_argument("root", type=Path, help="osu!lazer data directory (with client.realm and files/)")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("features", help="Precompute auxiliary audio features without loading V32")
    add_data_args(p)
    add_feature_args(p)
    p.add_argument("--tokens", type=int, default=96, help="MAP tokens per window (selects the same windows as training)")
    p.add_argument("--windows", type=int, default=10, help="Training windows to cache")
    add_eval_args(p, every=False, samples=False)
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("train", help="SFT warm-up and/or GRPO into a LoRA adapter")
    add_data_args(p)
    p.add_argument("output", type=Path, help="Adapter output directory")
    add_feature_args(p)
    add_adapter_args(p)
    add_architecture_args(p)
    add_training_args(p)
    add_eval_args(p)
    p.add_argument(
        "--eval-rest-windows",
        type=int,
        default=24,
        help="Held-out rest and mapped windows scored by the rest probe at every eval (0 = off)",
    )
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("ablate", help="Train and compare auxiliary-encoder variants on held-out tracks")
    add_data_args(p)
    p.add_argument("output", type=Path, help="Directory for one adapter per variant plus ablation_summary.json")
    p.add_argument("--variants", nargs="+", choices=list(ABLATION_VARIANTS), default=list(ABLATION_VARIANTS))
    add_feature_args(p, aux=False)
    add_architecture_args(p)
    add_training_args(p)
    add_eval_args(p, tracks=1)
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("eval", help="Held-out evaluation of an adapter (or stock V32)")
    add_data_args(p, splits=False)
    p.add_argument("--resume", type=Path, help="Adapter to evaluate (omit for stock V32)")
    p.add_argument("--decoder-only", action="store_true", help="Adapter keeps the V32 encoder frozen")
    p.add_argument("--diff-cond", action="store_true", help="Evaluate with precomputed frozen-encoder windows")
    add_feature_args(p, aux=False)
    p.add_argument("--tokens", type=int, default=96, help="MAP tokens per window")
    p.add_argument("--temperature", type=float, default=0.9, help="Eval sampling temperature (matches v32.yaml)")
    p.add_argument("--top-p", type=float, default=0.9, help="Eval nucleus sampling top-p (matches v32.yaml)")
    add_eval_args(p, tracks=1, every=False)
    p.add_argument("--ablate-gates", action="store_true", help="Also evaluate with each fusion branch gated off")
    p.add_argument("--out", type=Path, help="Write results as JSON")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("pairs", help="Sample blind A/B beatmap pairs with synced audio clips")
    add_data_args(p, tracks=300, cycle_length=24)
    p.add_argument("output", type=Path, help="Output directory for pairs, audio clips, and tensors")
    p.add_argument("--resume", type=Path, help="Adapter to sample from")
    add_feature_args(p)
    p.add_argument("--count", type=int, default=60, help="Number of A/B pairs to generate")
    p.add_argument("--tokens", type=int, default=192, help="Max MAP tokens per candidate (~8-12s)")
    p.add_argument("--min-hits", type=int, default=3, help="Minimum decoded hit objects per candidate")
    p.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    p.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top-p")
    p.add_argument("--skip-windows", type=int, default=0, help="Usable windows to skip before sampling")
    p.add_argument("--append", action="store_true", help="Append new pairs to an existing directory")
    p.set_defaults(func=cmd_pairs, seed=42)

    p = sub.add_parser("rate", help="Local synced audio + osu! playfield A/B rater UI")
    p.add_argument("pairs_dir", type=Path, help="Pair directory created by `rl pairs`")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="Open the rater URL in the default browser")
    p.set_defaults(func=lambda parser, opts: rlhf.serve_rater(opts))

    p = sub.add_parser("song-maps", help="Generate full-song maps from two adapters for long-clip A/B rating")
    p.add_argument("output", type=Path, help="Directory for <song>/<model>.osu files and manifest.json")
    p.add_argument("--model", type=song_maps.parse_model, action="append", required=True,
                   help="NAME=ADAPTER_DIR (exactly two; the first is the one later training resumes from)")
    p.add_argument("--song", type=song_maps.parse_song, action="append", required=True, help="AUDIO|ARTIST|TITLE")
    p.add_argument("--difficulty", type=float, default=5.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache", type=Path, help="Auxiliary feature cache directory")
    p.set_defaults(func=song_maps.generate_song_maps)

    p = sub.add_parser("pairs-from-maps", help="Cut `rl song-maps` output into long, window-aligned blind A/B clips")
    p.add_argument("maps_dir", type=Path, help="Directory with manifest.json from `rl song-maps`")
    p.add_argument("output", type=Path, help="Output pair directory (pairs.jsonl, audio/, tensors/)")
    p.add_argument("--windows-per-clip", type=int, default=2, help="Consecutive ~16.4s model windows per clip")
    p.add_argument("--min-objects", type=int, default=8, help="Minimum hit objects per side in a clip")
    p.add_argument("--resume-model", help="Manifest model name that training should start from (default: first)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=lambda parser, opts: rlhf.pairs_from_maps(opts))

    p = sub.add_parser("dpo", help="SimPO/DPO fine-tuning on rated A/B preferences")
    p.add_argument("pairs_dirs", type=Path, nargs="+",
                   help="One or more rated pair directories (pairs.jsonl + ratings.jsonl) to train on together")
    p.add_argument("output", type=Path, help="Output directory for the preference-tuned adapter")
    p.add_argument("--resume", type=Path, help="Starting adapter (defaults to the first directory's manifest)")
    add_feature_args(p)
    p.add_argument("--loss", choices=["simpo", "dpo"], default="simpo",
                   help="simpo: reference-free length-normalized margin loss; dpo: cDPO against the starting policy")
    p.add_argument("--gamma", type=float, default=0.3, help="SimPO target reward margin (applied after beta scaling)")
    p.add_argument("--nll-weight", type=float, default=0.1,
                   help="RPO-style anchor: weight of mean per-token NLL on the chosen map (0 disables)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=4, help="Preference pairs per optimizer step")
    p.add_argument("--beta", type=float, default=2.0, help="Preference logit scale (2.0 length-normalized, ~0.1 for DPO with --no-length-normalize)")
    p.add_argument("--label-smoothing", type=float, default=0.05, help="cDPO label smoothing for noisy human votes")
    p.add_argument("--no-length-normalize", dest="length_normalize", action="store_false", default=True)
    p.add_argument("--lr", type=float, default=1e-5, help="V32 LoRA learning rate")
    p.add_argument("--proj-lr", type=float, default=3e-5, help="Fusion projection learning rate")
    p.add_argument("--gate-lr", type=float, default=3e-4, help="Fusion gate learning rate")
    p.add_argument("--dataset", type=Path, help="Dataset for held-out eval before/after preference tuning")
    p.add_argument("--lazer", action="store_true", help="Treat --dataset as an osu!lazer root")
    p.add_argument("--ranked-statuses", default=None, help="osu! statuses for held-out eval (default 1,2,3,4 with --lazer)")
    p.add_argument("--eval-tracks", type=int, default=0)
    p.add_argument("--eval-start", type=int, default=None)
    p.add_argument("--eval-windows", type=int, default=20)
    p.add_argument("--eval-tokens", type=int, default=96)
    p.add_argument("--eval-samples", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=lambda parser, opts: rlhf.train_dpo(opts))
    return parser


# --- shared setup -----------------------------------------------------------------------------------------------

def open_dataset(parser, opts):
    """Resolve --lazer to its MMRS-style index and check the dataset and device."""
    if opts.lazer:
        from mapperatorinator.dataset.lazer import index_lazer
        try:
            opts.dataset = index_lazer(opts.dataset, refresh=False)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"Lazer metadata: {opts.dataset}")
    if not (opts.dataset / "metadata.parquet").is_file():
        parser.error("Expected metadata.parquet in the MMRS dataset directory")
    if opts.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device available")


def check_resume(parser, resume):
    if resume is not None and not (resume / "adapter_config.json").is_file():
        parser.error(f"Expected adapter_config.json inside --resume directory: {resume}")


def check_cache(parser, opts, aux):
    if opts.cache and not aux:
        parser.error("--cache requires auxiliary encoders")
    if opts.cached_only and not opts.cache:
        parser.error("--cached-only requires --cache")
    output = getattr(opts, "output", None)
    if opts.cache and output and opts.cache.resolve().is_relative_to(output.resolve()):
        parser.error("Keep the cache outside the output directory")


def check_training_args(parser, opts):
    if opts.group < 2 or min(opts.tracks, opts.cycle_length, opts.tokens, opts.epochs, opts.eval_windows,
                             opts.eval_samples, opts.sft_accum) < 1:
        parser.error("Use at least two candidates and positive counts")
    if opts.steps < 0 or (opts.steps == 0 and opts.sft_steps == 0):
        parser.error("Use positive --steps (or --steps 0 together with --sft-steps > 0)")
    if min(opts.save_every, opts.eval_tracks, opts.eval_every, opts.sft_steps, opts.sft_eval_every, opts.windows_per_map) < 0:
        parser.error("Counts must be non-negative")
    if not (0.0 <= opts.sft_lookback < 1.0) or opts.sft_timing_jitter < 0 or opts.sft_rhythm_weight <= 0.0:
        parser.error("Invalid SFT lookback, timing jitter, or rhythm weight")
    if opts.eval_start is not None and opts.eval_start < 0:
        parser.error("--eval-start must be non-negative")
    if opts.skip_groups is not None and opts.skip_groups < 0:
        parser.error("--skip-groups must be non-negative")
    if (
        not (0 < opts.lr < 1 and 0 < opts.proj_lr < 1 and 0 < opts.gate_lr < 1)
        or not (0 < opts.sft_lr < 1 and 0 < opts.sft_proj_lr < 1 and 0 < opts.sft_gate_lr < 1)
        or not 0 <= opts.beta < float("inf")
        or not 0 < opts.temperature < float("inf")
        or not 0 < opts.top_p <= 1.0
    ):
        parser.error("Invalid learning rate, KL penalty, or sampling parameters")


def check_output(parser, opts, resume=None):
    in_place = resume is not None and opts.output.resolve() == resume.resolve()
    if opts.output.exists() and not in_place:
        parser.error("Output directory already exists (pass --resume with the same path to continue in place)")


def load_session(parser, opts, aux, *, tracks, eval_tracks, eval_only=False):
    """Track splits, training config (seeded), auxiliary features and the V32 loaders for one command."""
    try:
        train_end, eval_start, eval_end = resolve_track_splits(
            opts.dataset,
            train_tracks=tracks,
            eval_tracks=eval_tracks,
            eval_start=opts.eval_start,
            eval_only=eval_only,
        )
    except ValueError as error:
        parser.error(str(error))
    args = load_config(
        opts.dataset,
        train_end,
        opts.device,
        eval_start=eval_start,
        eval_end=eval_end,
        seed=opts.seed,
        cycle_length=getattr(opts, "cycle_length", 16),
    )
    try:
        apply_data_filters(args, opts, opts.dataset)
    except ValueError as error:
        parser.error(str(error))
    setup_args(args)
    features = Features(aux, opts.cache, require_cached=opts.cached_only)
    model_loader, tokenizer_loader = load_model_loaders(
        args.pretrained_path,
        args,
        device=torch.device(opts.device),
        attn_implementation="sdpa",
        gamemode=0,
    )
    return args, (train_end, eval_start, eval_end), features, model_loader, tokenizer_loader()


def prepare_eval_windows(opts, args, tokenizer, splits, *, base=None, features=None, freeze_encoder=False):
    _, eval_start, eval_end = splits
    if eval_end <= eval_start:
        return None
    needs_audio_meta = features is not None and any(n in SONG_SOURCES for n in features.names)
    windows = collect_eval_windows(
        build_dataset(args, tokenizer, test=True, audio_meta=needs_audio_meta),
        tokenizer,
        args,
        max_windows=opts.eval_windows,
        tokens=opts.tokens,
        device=opts.device,
        base_encoder=base.get_encoder() if freeze_encoder else None,
        features=features,
    )
    if not windows:
        raise SystemExit("No usable held-out eval windows found")
    print(f"Prepared {len(windows)} held-out window(s) from tracks [{eval_start}, {eval_end})", flush=True)
    return windows


# --- commands ---------------------------------------------------------------------------------------------------

def cmd_index(parser, opts):
    from mapperatorinator.dataset.lazer import index_lazer
    try:
        dataset = index_lazer(opts.root, refresh=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Lazer metadata: {dataset}")
    print_lazer_index_summary(dataset)


def cmd_features(parser, opts):
    aux = aux_names(opts.aux)
    if not (aux and opts.cache):
        parser.error("features requires --aux and --cache")
    if min(opts.windows, opts.tokens, opts.eval_windows) < 1 or opts.eval_tracks < 0:
        parser.error("Counts must be positive")
    open_dataset(parser, opts)
    args, splits, features, _, tokenizer = load_session(parser, opts, aux, tracks=opts.tracks, eval_tracks=opts.eval_tracks)

    needs_audio_meta = any(n in SONG_SOURCES for n in aux)
    cached = 0
    for _, _, conditions, _, _ in iter_windows(
        DataLoader(build_dataset(args, tokenizer, audio_meta=needs_audio_meta), batch_size=1),
        tokenizer,
        args.data,
        opts.tokens,
    ):
        feat_kwargs = {}
        if "audio_path" in conditions:
            feat_kwargs["audio_paths"] = conditions["audio_path"]
        if "window_start_ms" in conditions:
            feat_kwargs["window_starts_ms"] = conditions["window_start_ms"]
        if "audio_speed" in conditions:
            feat_kwargs["audio_speeds"] = conditions["audio_speed"]
        features(conditions["frames"].to(opts.device), **feat_kwargs)
        cached += 1
        print(f"Cached window {cached}", flush=True)
        if cached >= opts.windows:
            break
    _, eval_start, eval_end = splits
    if eval_end > eval_start:
        collect_eval_windows(
            build_dataset(args, tokenizer, test=True, audio_meta=needs_audio_meta),
            tokenizer,
            args,
            max_windows=opts.eval_windows,
            tokens=opts.tokens,
            device=opts.device,
            features=features,
            precompute=True,
        )
    if not cached:
        raise SystemExit("No usable map windows found")


def cmd_train(parser, opts):
    check_training_args(parser, opts)
    check_resume(parser, opts.resume)
    try:
        aux = resolve_aux(opts.aux, opts.resume)
    except ValueError as error:
        parser.error(str(error))
    if opts.sft_steps > 0 and opts.steps == 0 and opts.sft_target == "fusion" and not aux and not opts.diff_cond:
        parser.error("--sft-target fusion with --steps 0 requires auxiliary encoders or --diff-cond")
    check_cache(parser, opts, aux)
    check_output(parser, opts, opts.resume)
    open_dataset(parser, opts)

    args, splits, features, model_loader, tokenizer = load_session(
        parser, opts, aux, tracks=opts.tracks, eval_tracks=opts.eval_tracks
    )
    base = model_loader()

    diff_params_predictor = None
    if opts.train_diff_params:
        train_end, eval_start, eval_end = splits
        print("Training difficulty parameter predictor (CS, AR, OD, HP, SV)...", flush=True)
        diff_params_predictor, dp_metrics = train_diff_params_predictor(
            opts.dataset,
            train_end=train_end,
            eval_start=eval_start,
            eval_end=eval_end,
            ranked_statuses=args.data.ranked_statuses,
            seed=args.seed,
            device=opts.device,
        )
        print(
            f"Difficulty predictor trained on {dp_metrics['train_maps']} map(s) across {dp_metrics['unique_songs']} song(s): "
            f"train_mae={dp_metrics['train_mae']}",
            flush=True,
        )
        if "eval_mae" in dp_metrics:
            print(
                f"Held-out predictor MAE ({dp_metrics['eval_maps']} map(s)): "
                f"model={dp_metrics['eval_mae']} vs defaults={dp_metrics['default_mae']}",
                flush=True,
            )
    elif opts.resume is not None:
        diff_params_predictor = load_diff_params_predictor(opts.resume, device="cpu")

    use_diff_cond = opts.diff_cond or (opts.resume is not None and has_diff_cond(opts.resume))
    eval_windows = prepare_eval_windows(
        opts, args, tokenizer, splits,
        base=base,
        features=features if aux else None,
        freeze_encoder=bool(aux) or opts.decoder_only or use_diff_cond,
    )
    rest_probe_items = None
    if eval_windows and opts.eval_rest_windows > 0:
        needs_audio_meta = any(n in SONG_SOURCES for n in aux)
        rest_probe_items = collect_rest_probe(
            build_dataset(args, tokenizer, test=True, audio_meta=needs_audio_meta),
            tokenizer,
            args,
            max_each=opts.eval_rest_windows,
        )
        n_rest = sum(1 for *_, rest_window in rest_probe_items if rest_window)
        print(
            f"Prepared rest probe: {n_rest} rest + {len(rest_probe_items) - n_rest} mapped held-out window(s)",
            flush=True,
        )
    run_training(
        base=base,
        tokenizer=tokenizer,
        args=args,
        opts=opts,
        names=aux,
        decoder_only=opts.decoder_only,
        output=opts.output,
        features=features,
        eval_windows=eval_windows,
        resume=opts.resume,
        ablate_eval=bool(aux) or use_diff_cond,
        use_diff_cond=opts.diff_cond,
        diff_params_predictor=diff_params_predictor,
        rest_probe_items=rest_probe_items,
    )


def cmd_ablate(parser, opts):
    check_training_args(parser, opts)
    if opts.eval_tracks < 1:
        parser.error("ablate requires --eval-tracks >= 1 to compare variants on held-out tracks")
    variants = list(dict.fromkeys(opts.variants))
    if opts.steps == 0 and opts.sft_target == "fusion" and "decoder_only" in variants:
        parser.error("decoder_only has no fusion layers for fusion-only SFT (--steps 0); drop it from --variants or use --sft-target all")
    aux = [n for n in SOURCES if any(n in variant_aux(v) for v in variants)]
    check_cache(parser, opts, aux)
    check_output(parser, opts)
    open_dataset(parser, opts)

    args, splits, features, model_loader, tokenizer = load_session(
        parser, opts, aux, tracks=opts.tracks, eval_tracks=opts.eval_tracks
    )
    base = model_loader()
    eval_windows = prepare_eval_windows(
        opts, args, tokenizer, splits, base=base, features=features if aux else None, freeze_encoder=True
    )

    opts.output.mkdir(parents=True, exist_ok=True)
    summary, posthoc = {}, {}
    for variant in variants:
        names = variant_aux(variant)
        print(f"\n=== Ablation variant: {variant} (aux={names or 'none'}) ===", flush=True)
        v_features = Features(names, opts.cache, require_cached=opts.cached_only)
        v_features.providers = {k: v for k, v in features.providers.items() if k in names}
        model, result = run_training(
            base=base,
            tokenizer=tokenizer,
            args=args,
            opts=opts,
            names=names,
            decoder_only=True,
            output=opts.output / variant,
            features=v_features,
            eval_windows=filter_eval_windows(eval_windows, names),
            ablate_eval=len(names) > 1,
        )
        features.providers.update(v_features.providers)
        if result is not None:
            summary.setdefault("base", result["base"])
            summary[variant] = result["full" if "full" in result else "policy"]
            if len(names) > 1:
                posthoc[variant] = result
        base = unwrap_base_model(model)
    print(f"\n=== Ablation comparison ===\n{format_eval_table(summary)}", flush=True)
    write_json_atomic(opts.output / "ablation_summary.json", {"variants": summary, "posthoc": posthoc})
    print(f"Saved ablation summary to {opts.output / 'ablation_summary.json'}", flush=True)


def cmd_eval(parser, opts):
    if min(opts.eval_tracks, opts.eval_windows, opts.eval_samples, opts.tokens) < 1:
        parser.error("Counts must be positive")
    if opts.eval_start is not None and opts.eval_start < 0:
        parser.error("--eval-start must be non-negative")
    check_resume(parser, opts.resume)
    aux = resolve_aux(None, opts.resume)
    check_cache(parser, opts, aux)
    open_dataset(parser, opts)

    args, splits, features, model_loader, tokenizer = load_session(
        parser, opts, aux, tracks=1, eval_tracks=opts.eval_tracks, eval_only=True
    )
    base = model_loader()
    use_diff_cond = opts.diff_cond or (opts.resume is not None and has_diff_cond(opts.resume))
    eval_windows = prepare_eval_windows(
        opts, args, tokenizer, splits,
        base=base,
        features=features if aux else None,
        freeze_encoder=bool(aux) or opts.decoder_only or use_diff_cond,
    )
    model = base
    if opts.resume is not None:
        model, _, _ = load_or_init_model(
            base, args, names=aux, decoder_only=opts.decoder_only, device=opts.device, resume=opts.resume
        )
    # Stock V32 has no adapter, so only its "base" row is evaluated.
    results = evaluate_against_base(
        model,
        eval_windows,
        tokenizer,
        args.data,
        samples_per_window=opts.eval_samples,
        seed=args.seed,
        ablate=opts.ablate_gates,
        temperature=opts.temperature,
        top_p=opts.top_p,
    )
    print(f"\nHeld-out evaluation:\n{format_eval_table(results)}", flush=True)
    if opts.out:
        write_json_atomic(opts.out, results)
        print(f"Saved evaluation results to {opts.out}", flush=True)


def cmd_pairs(parser, opts):
    if min(opts.count, opts.tokens, opts.min_hits, opts.tracks, opts.cycle_length) < 1 or opts.skip_windows < 0:
        parser.error("Counts must be positive")
    check_resume(parser, opts.resume)
    rlhf.generate_pairs(opts)


def main(argv=None):
    parser = build_parser()
    opts = parser.parse_args(argv)
    opts.func(parser, opts)


if __name__ == "__main__":
    main()
