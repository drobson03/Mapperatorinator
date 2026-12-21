import hashlib
import logging
import multiprocessing
import sys

import utils.excepthook  # noqa
import os.path
import uuid
from functools import reduce
from pathlib import Path
import random

import hydra
import torch
from accelerate.utils import set_seed
from omegaconf import OmegaConf, DictConfig
from slider import Beatmap
from transformers.utils import cached_file, is_flash_attn_2_available
from importlib import metadata
from packaging.version import Version

import osu_diffusion
from utils import routed_pickle
from config import InferenceConfig
from diffusion_pipeline import DiffisionPipeline
from osuT5.osuT5.config import TrainConfig
from osuT5.osuT5.dataset.data_utils import events_of_type, TIMING_TYPES, merge_events
from osuT5.osuT5.inference import Preprocessor, Processor, Postprocessor, BeatmapConfig, GenerationConfig, \
    generation_config_from_beatmap, beatmap_config_from_beatmap, background_line
from osuT5.osuT5.inference.server import InferenceClient
from osuT5.osuT5.inference.super_timing_generator import SuperTimingGenerator
from osuT5.osuT5.breaks import add_break_periods
from osuT5.osuT5.model import Mapperatorinator
from osuT5.osuT5.rosu_metrics import compute_beatmap_metrics, format_beatmap_metrics
from osuT5.osuT5.tokenizer import ContextType
from osuT5.osuT5.utils import load_model_loaders, resolve_compatible_lora_path, resolve_model_checkpoint_path, get_model_checkpoint_subfolder
from osu_diffusion import DiT_models
from osu_diffusion.config import DiffusionTrainConfig


def get_default_logger():
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def assert_package_version(package_name: str, required_version: str):
    required_version = Version(required_version)
    try:
        installed_version = Version(metadata.version(package_name))
    except metadata.PackageNotFoundError as e:
        raise RuntimeError(
            f"Missing dependency: '{package_name}' is not installed. "
            "Please install requirements.txt."
        ) from e

    assert installed_version >= required_version, (
        f"{package_name}>={required_version} is required, but {installed_version} is installed. "
        f"Please install requirements.txt."
    )


def assert_package_versions():
    assert_package_version("transformers", "4.57.3")


def setup_inference_environment(seed: int):
    assert_package_versions()
    multiprocessing.set_start_method('spawn', force=True)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision('high')
    set_seed(seed)


def _cuda_native_bf16() -> bool:
    """Whether the current CUDA device supports bf16 natively (not emulated).

    Works on both NVIDIA (compute capability >= 8.0) and ROCm builds, unlike a
    raw compute-capability check whose numbering is NVIDIA-specific.
    """
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # torch < 2.3 has no emulation flag (and no emulation)
        return torch.cuda.is_bf16_supported()


def compile_device_and_seed(args: InferenceConfig, verbose=True):
    message = None
    if args.device == "auto":
        if torch.cuda.is_available():
            message = "Using CUDA for inference (auto-selected)."
            args.device = "cuda"
        elif torch.mps.is_available():
            message = "Using MPS for inference (auto-selected)."
            args.device = "mps"
        else:
            message = "Using CPU for inference (auto-selected fallback)."
            args.device = "cpu"
    elif args.device != "cpu":
        if args.device == "cuda":
            if not torch.cuda.is_available():
                message = "CUDA is not available. Falling back to CPU."
                args.device = "cpu"
        elif args.device == "mps":
            if not torch.mps.is_available():
                message = "MPS is not available. Falling back to CPU."
                args.device = "cpu"
        else:
            message = f"Requested device '{args.device}' not available. Falling back to CPU."
            args.device = "cpu"

    if verbose and message is not None:
        print(message)

    # Resolve precision against the device. bf16 is the default, but low
    # precision only helps on CUDA, and native bf16 needs hardware support
    # (Ampere or newer on NVIDIA); emulated bf16 on older GPUs is slower than
    # fp32. Fall back to fp32 there rather than risk fp16 numerics.
    message = None
    if args.precision in ("bf16", "fp16") and args.device != "cuda":
        message = f"{args.precision} precision requires CUDA; using fp32 on '{args.device}'."
        args.precision = "fp32"
    elif args.precision == "bf16" and args.device == "cuda" and not _cuda_native_bf16():
        message = ("GPU does not natively support bf16; falling back to fp32. "
                   "Set precision=fp16 manually if your GPU has fast fp16.")
        args.precision = "fp32"

    if verbose and message is not None:
        print(message)

    # The fast decoder loop uses CUDA graphs, which need a CUDA device. On CUDA
    # devices where graph capture fails at runtime (e.g. some ROCm setups) it
    # falls back to the stock generate loop on its own.
    if args.fast_decoder_loop and args.device != "cuda":
        if verbose:
            print(f"fast_decoder_loop requires CUDA; disabling on '{args.device}'.")
        args.fast_decoder_loop = False

    message = None
    if args.attn_implementation == "auto":
        if args.precision in ("bf16", "fp16") and args.device == "cuda" and is_flash_attn_2_available():
            message = "Using Flash Attention for attention (auto-selected)."
            args.attn_implementation = "flash_attention_2"
        else:
            message = "Using SDPA for attention (auto-selected)."
            args.attn_implementation = "sdpa"
    elif args.attn_implementation == "flash_attention_2":
        if not is_flash_attn_2_available():
            message = "Flash Attention is not available. Falling back to SDPA."
            args.attn_implementation = "sdpa"
        elif args.precision not in ("bf16", "fp16") or args.device != "cuda":
            message = "Flash Attention requires bf16/fp16 precision and CUDA device. Falling back to SDPA."
            args.attn_implementation = "sdpa"

    if verbose and message is not None:
        print(message)

    if args.seed is None:
        args.seed = random.randint(0, 2 ** 16)
        if verbose:
            print(f"Random seed: {args.seed}")


def compile_paths(args: InferenceConfig):
    # Convert paths to Path objects for easier manipulation
    beatmap_path = Path(args.beatmap_path) if args.beatmap_path else None
    output_path = Path(args.output_path) if args.output_path else None
    audio_path = Path(args.audio_path) if args.audio_path else None

    # Case 1: Beatmap path is provided - autofill audio and output
    if beatmap_path:
        if not beatmap_path.exists():
            raise ValueError(f"Beatmap file not found: {beatmap_path}")
        elif not beatmap_path.suffix.lower() == '.osu':
            raise ValueError(f"Beatmap file must have .osu extension: {beatmap_path}")

        try:
            beatmap = Beatmap.from_path(beatmap_path)

            # Autofill audio path if empty
            if not audio_path and beatmap.audio_filename:
                audio_path = beatmap_path.parent / beatmap.audio_filename

            # Autofill output path if empty
            if not output_path:
                output_path = beatmap_path.parent

        except Exception as e:
            raise ValueError(f"Error reading beatmap file: {e}")

    # Case 2: Audio path is provided but no output path - autofill output
    elif audio_path and audio_path.exists() and not output_path:
        output_path = audio_path.parent

    # Validate all paths
    valid_audio_extensions = {'.mp3', '.wav', '.ogg', '.m4a', '.flac'}
    if not audio_path:
        raise ValueError("Audio file path is required.")
    elif not audio_path.exists():
        raise ValueError(f"Audio file not found: {audio_path}")
    elif audio_path.suffix.lower() not in valid_audio_extensions:
        raise ValueError(
            f"Audio file must have one of the following extensions: {', '.join(valid_audio_extensions)}: {audio_path}")

    # Update args
    args.audio_path = str(audio_path) if audio_path else ""
    args.output_path = str(output_path) if output_path else ""
    args.beatmap_path = str(beatmap_path) if beatmap_path else ""


def compile_args_from_beatmap(args: InferenceConfig, verbose=True):
    beatmap_path = Path(args.beatmap_path)
    beatmap = Beatmap.from_path(beatmap_path)

    if beatmap.mode not in args.train.data.gamemodes and (any(
            c in [ContextType.MAP, ContextType.GD, ContextType.NO_HS] for c in args.in_context) or args.add_to_beatmap):
        raise ValueError(
            f"Reference beatmap mode {beatmap.mode} is not supported by the model. Supported modes: {args.train.data.gamemodes}")

    if verbose:
        print(f"Using metadata from beatmap: {beatmap.display_name}")
    generation_config = generation_config_from_beatmap(beatmap, beatmap_path)
    beatmap_config = beatmap_config_from_beatmap(beatmap)

    beatmap_args = {
        "gamemode": generation_config.gamemode,
        "beatmap_id": generation_config.beatmap_id,
        "difficulty": generation_config.difficulty,
        "mapper_id": generation_config.mapper_id,
        "descriptors": generation_config.descriptors,
        "hp_drain_rate": generation_config.hp_drain_rate,
        "circle_size": generation_config.circle_size,
        "overall_difficulty": generation_config.overall_difficulty,
        "approach_rate": generation_config.approach_rate,
        "slider_multiplier": generation_config.slider_multiplier,
        "slider_tick_rate": generation_config.slider_tick_rate,
        "hitsounded": generation_config.hitsounded,
        "keycount": generation_config.keycount,
        "hold_note_ratio": generation_config.hold_note_ratio,
        "scroll_speed_ratio": generation_config.scroll_speed_ratio,
        "bpm": beatmap_config.bpm,
        "offset": beatmap_config.offset,
        "title": beatmap_config.title,
        "title_unicode": beatmap_config.title_unicode,
        "artist": beatmap_config.artist,
        "artist_unicode": beatmap_config.artist_unicode,
        "creator": beatmap_config.creator,
        "version": beatmap_config.version,
        "source": beatmap_config.source,
        "background": str(beatmap_path.parent / beatmap.background) if beatmap.background else None,
        "preview_time": beatmap_config.preview_time,
    }

    for key, value in beatmap_args.items():
        if getattr(args, key) is None and value is not None:
            setattr(args, key, value)
            if verbose:
                print(f"Using beatmap {key} {value}")


def compile_default_args(args: InferenceConfig, verbose=True):
    # Track which difficulty parameters were not explicitly supplied so an adapter's
    # learned difficulty parameter predictor can populate them at generation time.
    diff_param_keys = ("circle_size", "approach_rate", "overall_difficulty", "hp_drain_rate", "slider_multiplier")
    args._auto_diff_params = {k for k in diff_param_keys if getattr(args, k, None) is None}

    # Populate fair defaults for any inherited args that need to be filled
    default_args = {
        "gamemode": 0,
        "hitsounded": True,
        "keycount": 4,
        "hp_drain_rate": 5,
        "circle_size": 4,
        "overall_difficulty": 8,
        "approach_rate": 9,
        "slider_multiplier": 1.4,
        "slider_tick_rate": 1,
        "bpm": 120,
        "offset": 0,
        "title": "Unknown Title",
        "artist": "Unknown Artist",
        "creator": "Mapperatorinator",
        "version": "Mapperatorinator",
        "source": "",
        "preview_time": -1,
    }

    for key, value in default_args.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
            if verbose:
                print(f"Using default {key} {value}")


def get_tags_dict(args: DictConfig | InferenceConfig):
    return dict(
        model=args.model_path,
        lora=args.lora_path,
        lookback=args.lookback,
        lookahead=args.lookahead,
        beatmap_id=args.beatmap_id,
        difficulty=args.difficulty,
        mapper_id=args.mapper_id,
        year=args.year,
        hitsounded=args.hitsounded,
        hold_note_ratio=args.hold_note_ratio,
        scroll_speed_ratio=args.scroll_speed_ratio,
        descriptors=f"\"[{','.join(args.descriptors)}]\"" if args.descriptors else None,
        negative_descriptors=f"\"[{','.join(args.negative_descriptors)}]\"" if args.negative_descriptors else None,
        timing_leniency=args.timing_leniency,
        seed=args.seed,
        add_to_beatmap=args.add_to_beatmap,
        start_time=args.start_time,
        end_time=args.end_time,
        in_context=f"[{','.join(ctx.value.upper() if isinstance(ctx, ContextType) else ctx for ctx in args.in_context)}]",
        cfg_scale=args.cfg_scale,
        temperature=args.temperature,
        timing_temperature=args.timing_temperature,
        mania_column_temperature=args.mania_column_temperature,
        taiko_hit_temperature=args.taiko_hit_temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        parallel=args.parallel,
        do_sample=args.do_sample,
        num_beams=args.num_beams,
        super_timing=args.super_timing,
        timer_num_beams=args.timer_num_beams,
        timer_bpm_threshold=args.timer_bpm_threshold,
        timer_cfg_scale=args.timer_cfg_scale,
        timer_iterations=args.timer_iterations,
        generate_positions=args.generate_positions,
        diff_cfg_scale=args.diff_cfg_scale,
        max_seq_len=args.max_seq_len,
        overlap_buffer=args.overlap_buffer,
    )


def compile_derived_args(args: InferenceConfig):
    # Any args that can be derived from other args
    derived_args = {
        "title_unicode": args.title,
        "artist_unicode": args.artist,
    }

    for key, value in derived_args.items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    if args.tags is None:
        # Create tags that describes args
        tags = get_tags_dict(args)
        # Filter to all non-default values
        defaults = get_tags_dict(OmegaConf.load("configs/inference/default.yaml"))
        tags = {k: v for k, v in tags.items() if v != defaults[k]}
        # To string separated by spaces
        args.tags = " ".join(f"{k}={v}" for k, v in tags.items())


def compile_args(args: InferenceConfig, verbose=True):
    """Validates and populates missing args."""
    compile_device_and_seed(args, verbose=verbose)
    compile_paths(args)

    if args.beatmap_path:
        compile_args_from_beatmap(args, verbose=verbose)
    else:
        compile_default_args(args, verbose=verbose)

    compile_derived_args(args)


def get_config(args: InferenceConfig):
    # Set defaults for generation config that does not allow an unknown value
    return GenerationConfig(
        gamemode=args.gamemode,
        beatmap_id=args.beatmap_id,
        difficulty=args.difficulty,
        mapper_id=args.mapper_id,
        year=args.year,
        hitsounded=args.hitsounded,
        hp_drain_rate=args.hp_drain_rate,
        circle_size=args.circle_size,
        overall_difficulty=args.overall_difficulty,
        approach_rate=args.approach_rate,
        slider_multiplier=args.slider_multiplier,
        slider_tick_rate=args.slider_tick_rate,
        keycount=args.keycount,
        hold_note_ratio=args.hold_note_ratio,
        scroll_speed_ratio=args.scroll_speed_ratio,
        descriptors=args.descriptors,
        negative_descriptors=args.negative_descriptors,
    ), BeatmapConfig(
        title=args.title,
        title_unicode=args.title_unicode,
        artist=args.artist,
        artist_unicode=args.artist_unicode,
        audio_filename=Path(args.audio_path).name,
        hp_drain_rate=args.hp_drain_rate,
        circle_size=(args.keycount if args.gamemode == 3 else args.circle_size) or 4,
        overall_difficulty=args.overall_difficulty,
        approach_rate=args.approach_rate,
        slider_multiplier=args.slider_multiplier,
        slider_tick_rate=args.slider_tick_rate,
        creator=args.creator,
        version=args.version,
        source=args.source,
        tags=args.tags,
        background_line=background_line(args.background),
        preview_time=args.preview_time,
        bpm=args.bpm,
        offset=args.offset,
        mode=args.gamemode,
    )


def supports_explicit_timing_output(args: InferenceConfig) -> bool:
    return any(ContextType.TIMING in context_type["out"] for context_type in args.train.data.context_types)


def should_generate_timing_context(args: InferenceConfig, output_type: list[ContextType]) -> bool:
    has_empty_or_none_context = len(args.in_context) == 0 or ContextType.NONE in args.in_context
    return has_empty_or_none_context and supports_explicit_timing_output(args) and any(
        context_type in output_type for context_type in [ContextType.TIMING, ContextType.MAP]
    )


def should_load_separate_timing_model(args: InferenceConfig, output_type: list[ContextType] | None = None) -> bool:
    output_type = args.output_type if output_type is None else output_type
    needs_generated_timing = (
        args.super_timing and (len(args.in_context) == 0 or ContextType.NONE in args.in_context)
    ) or should_generate_timing_context(args, output_type)

    if not needs_generated_timing:
        return False

    current_ckpt_path, current_subfolder = resolve_model_checkpoint_path(
        args.model_path,
        gamemode=args.gamemode,
        auto_select_gamemode_model=args.auto_select_gamemode_model,
    )
    base_ckpt_path, base_subfolder = resolve_model_checkpoint_path(
        args.model_path,
        gamemode=args.gamemode,
        auto_select_gamemode_model=False,
    )

    return current_ckpt_path != base_ckpt_path or current_subfolder != base_subfolder


def generate(
        args: InferenceConfig,
        *,
        audio_path: str = None,
        beatmap_path: str = None,
        output_path: str = None,
        generation_config: GenerationConfig,
        beatmap_config: BeatmapConfig,
        model: Mapperatorinator | InferenceClient,
        tokenizer,
        timing_model: Mapperatorinator | InferenceClient | None = None,
        timing_tokenizer=None,
        diff_model=None,
        diff_tokenizer=None,
        refine_model=None,
        verbose=True,
        logger=None,
):
    audio_path = args.audio_path if audio_path is None else audio_path
    beatmap_path = args.beatmap_path if beatmap_path is None else beatmap_path
    output_path = args.output_path if output_path is None else output_path
    logger = get_default_logger() if logger is None else logger.getChild(__name__)

    # Do some validation
    if not Path(audio_path).exists() or not Path(audio_path).is_file():
        raise FileNotFoundError(f"Provided audio file path does not exist: {audio_path}")
    if beatmap_path:
        beatmap_path_obj = Path(beatmap_path)
        if not beatmap_path_obj.exists() or not beatmap_path_obj.is_file():
            raise FileNotFoundError(f"Provided beatmap file path does not exist: {beatmap_path}")
        # Validate beatmap file type
        if beatmap_path_obj.suffix.lower() != '.osu':
            raise ValueError(f"Beatmap file must have .osu extension: {beatmap_path}")
    if (output_path is None or output_path == "") and (not args.add_to_beatmap or not args.overwrite_reference_beatmap or args.export_osz):
        raise ValueError("Output path is required.")

    preprocessor = Preprocessor(args, parallel=args.parallel)
    processor = Processor(args, model, tokenizer)
    postprocessor = Postprocessor(args, logger=logger)

    audio = preprocessor.load(audio_path)
    sequences = preprocessor.segment(audio)
    extra_in_context = {}
    output_type = args.output_type.copy()
    timing_model = model if timing_model is None else timing_model
    timing_tokenizer = tokenizer if timing_tokenizer is None else timing_tokenizer

    # Auto generate timing if not provided in in_context and required for the model and this output_type
    timing_events, timing_times, timing = None, None, None
    if args.super_timing and (len(args.in_context) == 0 or ContextType.NONE in args.in_context):
        super_timing_generator = SuperTimingGenerator(args, timing_model, timing_tokenizer)
        timing_events, timing_times = super_timing_generator.generate(audio, generation_config, verbose=verbose)
        timing = postprocessor.generate_timing(timing_events)
        if args.merge_redundant_redlines:
            timing = postprocessor.merge_redundant_redlines(
                timing, postprocessor.beat_marker_times(timing_events),
                end_ms=len(audio) / args.train.data.sample_rate * 1000.0)
        extra_in_context[ContextType.TIMING] = timing
        if ContextType.TIMING in output_type:
            output_type.remove(ContextType.TIMING)
    elif should_generate_timing_context(args, output_type):
        # Generate timing context with the base model and reuse it for the main generation pass.
        timing_processor = Processor(args, timing_model, timing_tokenizer)
        timing_events, timing_times = timing_processor.generate(
            sequences=sequences,
            generation_config=generation_config,
            in_context=[ContextType.NONE],
            out_context=[ContextType.TIMING],
            beatmap_path=beatmap_path,
            verbose=verbose,
        )[0]
        timing_events, timing_times = events_of_type(timing_events, timing_times, TIMING_TYPES)
        timing = postprocessor.generate_timing(timing_events)
        if args.merge_redundant_redlines:
            timing = postprocessor.merge_redundant_redlines(
                timing, postprocessor.beat_marker_times(timing_events),
                end_ms=len(audio) / args.train.data.sample_rate * 1000.0)
        extra_in_context[ContextType.TIMING] = timing
        if ContextType.TIMING in output_type:
            output_type.remove(ContextType.TIMING)
    elif ContextType.TIMING in args.in_context or (
            args.train.data.add_timing and any(t in args.in_context for t in [ContextType.GD, ContextType.NO_HS])):
        # Exact timing is provided in the other beatmap, so we don't need to generate it
        timing = [tp for tp in Beatmap.from_path(Path(beatmap_path)).timing_points if tp.parent is None]

    # Predict song- and SR-appropriate (CS, AR, OD, HP, SliderMultiplier) when the adapter
    # provides a learned difficulty parameter predictor and the user left those fields unset.
    predictor = getattr(model, "diff_params_predictor", None)
    auto_diff_params = getattr(args, "_auto_diff_params", None)
    if predictor is not None and auto_diff_params and generation_config.gamemode == 0:
        bpm_est = beatmap_config.bpm or 150.0
        if timing:
            red_bpms = [60000.0 / tp.ms_per_beat for tp in timing if getattr(tp, "ms_per_beat", 0) > 0]
            if red_bpms:
                red_bpms.sort()
                bpm_est = red_bpms[len(red_bpms) // 2]
        predicted = predictor.predict(
            target_difficulty=generation_config.difficulty if generation_config.difficulty is not None else 5.0,
            audio=audio,
            sample_rate=args.train.data.sample_rate,
            bpm=bpm_est,
        )
        applied = {}
        for key, value in predicted.items():
            if key in auto_diff_params:
                setattr(generation_config, key, value)
                setattr(beatmap_config, key, value)
                applied[key] = value
        if verbose and applied:
            summary = ", ".join(f"{k}={v}" for k, v in applied.items())
            print(f"Predicted difficulty params: {summary}")

    # Generate beatmap (optionally evaluating multiple seeds to pick the best rosu-pp SR calibration)
    sr_candidates = max(1, int(getattr(args, "sr_candidates", 1) or 1))
    use_sr_calibration = (
        sr_candidates > 1
        and len(output_type) > 0
        and generation_config.gamemode == 0
        and generation_config.difficulty is not None
    )
    num_attempts = sr_candidates if use_sr_calibration else 1
    best_result = None
    best_metrics = None
    best_score = float("inf")
    enc_hidden_cache = {} if use_sr_calibration else None

    for attempt in range(num_attempts):
        if attempt > 0 and args.seed is not None:
            setup_inference_environment(int(args.seed) + attempt)

        if len(output_type) > 0:
            raw_result = processor.generate(
                sequences=sequences,
                generation_config=generation_config,
                in_context=args.in_context,
                out_context=output_type,
                beatmap_path=beatmap_path,
                extra_in_context=extra_in_context,
                enc_hidden_cache=enc_hidden_cache,
                verbose=verbose,
            )

            events, _ = reduce(merge_events, raw_result)

            cand_timing = timing
            if cand_timing is None and (ContextType.TIMING in args.output_type or args.train.data.add_timing):
                cand_timing = postprocessor.generate_timing(events)

            # Resnap timing events
            if args.resnap_events and cand_timing is not None:
                events = postprocessor.resnap_events(events, cand_timing)
        else:
            events = timing_events
            cand_timing = timing

        # Generate positions with diffusion
        if args.generate_positions and args.gamemode in [0, 2] and ContextType.MAP in output_type:
            diffusion_pipeline = DiffisionPipeline(args, diff_model, diff_tokenizer, refine_model)
            events = diffusion_pipeline.generate(
                events=events,
                generation_config=generation_config,
                timing=cand_timing,
                verbose=verbose,
            )

        cand_result = postprocessor.generate(
            events=events,
            beatmap_config=beatmap_config,
            timing=cand_timing,
        )

        cand_metrics = (
            compute_beatmap_metrics(content=cand_result, lazer=True)
            if generation_config.gamemode == 0
            else None
        )
        if use_sr_calibration:
            if cand_metrics is not None:
                sr_err = abs(cand_metrics.stars - float(generation_config.difficulty))
                mean_strain = max(cand_metrics.mean_aim_strain, cand_metrics.mean_speed_strain, 1.0)
                peak_strain = max(cand_metrics.max_aim_strain, cand_metrics.max_speed_strain)
                spike_penalty = 0.15 * max(0.0, (peak_strain / mean_strain) - 2.5)
                score = sr_err + spike_penalty
            else:
                score = float("inf")
            if verbose:
                summary = (
                    format_beatmap_metrics(cand_metrics, target_sr=generation_config.difficulty)
                    if cand_metrics is not None
                    else "rosu-pp: unavailable"
                )
                print(f"Candidate {attempt + 1}/{num_attempts}: {summary}")
            if best_result is None or score < best_score:
                best_score = score
                best_result = cand_result
                best_metrics = cand_metrics
        else:
            best_result = cand_result
            best_metrics = cand_metrics

    result = best_result
    if verbose and best_metrics is not None:
        print(format_beatmap_metrics(best_metrics, target_sr=generation_config.difficulty))

    if args.add_to_beatmap:
        result = postprocessor.add_to_beatmap(result, beatmap_path)
        if verbose:
            logger.info(f"Merged generated content with reference beatmap")

    if args.add_breaks:
        result = add_break_periods(result, min_gap_ms=args.break_min_gap_ms)

    if args.add_to_beatmap and args.overwrite_reference_beatmap:
        output_osu_path = Path(beatmap_path)
    else:
        # noinspection PyTypeChecker
        output_osu_path = Path(output_path) / f"beatmap{str(uuid.uuid4().hex)}.osu"

    if args.export_osz:
        # noinspection PyTypeChecker
        result_path = Path(output_path) / f"beatmap{str(uuid.uuid4().hex)}.osz"
        postprocessor.export_osz(result_path, result, output_osu_path.name, audio_path, args.background)
        if verbose:
            logger.info(f"Generated .osz saved to {result_path}")
    else:
        result_path = output_osu_path
        postprocessor.write_result(result_path, result)
        if verbose:
            logger.info(f"Generated beatmap saved to {result_path}")


    return result, result_path


def load_model_with_server(ckpt_path: str | Path | None, t5_args: TrainConfig, device, max_batch_size: int = 8,
                           use_server: bool = False, precision: str = "fp32", attn_implementation: str = "sdpa",
                           eval_mode: bool = True, lora_path=None, gamemode: int | None = None,
                           auto_select_gamemode_model: bool = True, fast_decoder_loop: bool = False):
    model_loader, tokenizer_loader = load_model_loaders(
        ckpt_path=ckpt_path,
        t5_args=t5_args,
        device=device,
        precision=precision,
        attn_implementation=attn_implementation,
        eval_mode=eval_mode,
        pickle_module=routed_pickle,
        lora_path=lora_path,
        gamemode=gamemode,
        auto_select_gamemode_model=auto_select_gamemode_model,
    )

    return InferenceClient(
        model_loader,
        tokenizer_loader,
        max_batch_size=max_batch_size,
        fast_decoder_loop=fast_decoder_loop,
        socket_path=get_server_address(
            ckpt_path,
            lora_path=lora_path,
            gamemode=gamemode,
            auto_select_gamemode_model=auto_select_gamemode_model,
        ),
    ) if use_server else model_loader(), tokenizer_loader()


def get_server_address(
        ckpt_path_str: str | Path | None,
        lora_path: str | Path | None = None,
        gamemode: int | None = None,
        auto_select_gamemode_model: bool = True,
):
    """
    Get a valid socket address for the OS and model version.
    """
    resolved_ckpt_path, subfolder = resolve_model_checkpoint_path(
        ckpt_path_str,
        gamemode=gamemode,
        auto_select_gamemode_model=auto_select_gamemode_model,
    )
    ckpt_path_str = "" if not resolved_ckpt_path else (resolved_ckpt_path.as_posix() if isinstance(resolved_ckpt_path, Path) else str(resolved_ckpt_path))
    if subfolder:
        ckpt_path_str = f"{ckpt_path_str}/{subfolder}"
    ckpt_subfolder = get_model_checkpoint_subfolder(resolved_ckpt_path, subfolder)
    effective_lora_path, _ = resolve_compatible_lora_path(
        lora_path,
        ckpt_subfolder=ckpt_subfolder,
        verbose=False,
    )
    if effective_lora_path:
        effective_lora_str = effective_lora_path.as_posix() if isinstance(effective_lora_path, Path) else str(effective_lora_path)
        ckpt_path_str = f"{ckpt_path_str}__lora__{effective_lora_str}"
    raw_key = ckpt_path_str
    ckpt_path_str = ckpt_path_str.replace(" ", "_").replace("/", "_").replace("\\", "_").replace(".", "_")
    # Check if the OS supports Unix sockets
    if os.name == 'posix':
        # Use a Unix socket for Linux and macOS (sun_path limit is 108 bytes on Linux, 104 on macOS)
        socket_path = f"/tmp/{ckpt_path_str}.sock"
        if len(socket_path.encode("utf-8")) > 96:
            digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:24]
            prefix = ckpt_path_str.encode("ascii", "ignore").decode("ascii")[:40].rstrip("_")
            name = f"{prefix}_{digest}" if prefix else f"mapperatorinator_{digest}"
            socket_path = f"/tmp/{name}.sock"
        return socket_path
    else:
        # Use a Windows named pipe
        pipe_path = fr"\\.\pipe\{ckpt_path_str}"
        if len(pipe_path) > 240:
            digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:24]
            prefix = ckpt_path_str[:80].rstrip("_")
            name = f"{prefix}_{digest}" if prefix else f"mapperatorinator_{digest}"
            pipe_path = fr"\\.\pipe\{name}"
        return pipe_path


def load_diff_model(
        ckpt_path,
        diff_args: DiffusionTrainConfig,
        device,
):
    if not os.path.exists(ckpt_path) and ckpt_path != "":
        tokenizer_file = cached_file(ckpt_path, "tokenizer.pkl")
        model_file = cached_file(ckpt_path, "model_ema.pkl")
    else:
        ckpt_path = Path(ckpt_path)
        tokenizer_file = ckpt_path / "tokenizer.pkl"
        model_file = ckpt_path / "model_ema.pkl"

    tokenizer_state = torch.load(tokenizer_file, pickle_module=routed_pickle, weights_only=False)
    tokenizer = osu_diffusion.utils.tokenizer.Tokenizer()
    tokenizer.load_state_dict(tokenizer_state)

    ema_state = torch.load(model_file, pickle_module=routed_pickle, weights_only=False, map_location=device)
    model = DiT_models[diff_args.model.model](
        context_size=diff_args.model.context_size,
        class_size=tokenizer.num_tokens,
    ).to(device)
    model.load_state_dict(ema_state)
    model.eval()  # important!
    return model, tokenizer


@hydra.main(config_path="configs/inference", config_name="v32", version_base="1.1")
def main(args: InferenceConfig):
    args = OmegaConf.to_object(args) if isinstance(args, DictConfig) else args
    compile_args(args)
    setup_inference_environment(args.seed)

    model, tokenizer = load_model_with_server(args.model_path, args.train, args.device,
                                              max_batch_size=args.max_batch_size, use_server=args.use_server,
                                              precision=args.precision, attn_implementation=args.attn_implementation,
                                              lora_path=args.lora_path, gamemode=args.gamemode,
                                              auto_select_gamemode_model=args.auto_select_gamemode_model,
                                              fast_decoder_loop=args.fast_decoder_loop)

    timing_model, timing_tokenizer = None, None
    if should_load_separate_timing_model(args):
        print("Using base model for timing generation.")
        timing_model, timing_tokenizer = load_model_with_server(
            args.model_path,
            args.train,
            args.device,
            max_batch_size=args.max_batch_size,
            use_server=args.use_server,
            precision=args.precision,
            attn_implementation=args.attn_implementation,
            gamemode=args.gamemode,
            auto_select_gamemode_model=False,
            fast_decoder_loop=args.fast_decoder_loop,
        )

    diff_model, diff_tokenizer, refine_model = None, None, None
    if args.generate_positions:
        diff_model, diff_tokenizer = load_diff_model(args.diff_ckpt, args.diffusion, args.device)

        if os.path.exists(args.diff_refine_ckpt):
            refine_model = load_diff_model(args.diff_refine_ckpt, args.diffusion, args.device)[0]

        if args.compile:
            diff_model.forward = torch.compile(diff_model.forward, mode="reduce-overhead", fullgraph=True)

    generation_config, beatmap_config = get_config(args)

    return generate(
        args,
        generation_config=generation_config,
        beatmap_path=args.beatmap_path,
        beatmap_config=beatmap_config,
        model=model,
        tokenizer=tokenizer,
        timing_model=timing_model,
        timing_tokenizer=timing_tokenizer,
        diff_model=diff_model,
        diff_tokenizer=diff_tokenizer,
        refine_model=refine_model,
    )


if __name__ == "__main__":
    main()
