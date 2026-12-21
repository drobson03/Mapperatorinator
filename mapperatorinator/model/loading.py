"""Load Mapperatorinator checkpoints (HF hub or local) together with their tokenizers and LoRA metadata."""
import json
import re
from pathlib import Path

import torch
from transformers.utils import cached_file

from mapperatorinator.config import TrainConfig
from mapperatorinator.event import EventType
from mapperatorinator.model.configuration_mapperatorinator import MapperatorinatorConfig
from mapperatorinator.model.modeling_mapperatorinator import Mapperatorinator
from mapperatorinator.tokenizer import Tokenizer

LORA_METADATA_FILENAME = "mapperatorinator_lora_metadata.json"
_GAMEMODE_SUBFOLDER_PATTERN = re.compile(r"^gamemode=(\d+)$")



def _get_model_config(
        args: TrainConfig,
        tokenizer: Tokenizer,
        dtype: torch.dtype,
        attn_implementation: str,
) -> MapperatorinatorConfig:
    return MapperatorinatorConfig(
        backbone_model_name=args.model.name,
        backbone_overwrite=args.model.overwrite,
        backbone_add_config=args.model.add_config,
        vocab_size_in=tokenizer.vocab_size_in,
        vocab_size_out=tokenizer.vocab_size_out,
        sample_rate=args.model.spectrogram.sample_rate,
        n_fft=args.model.spectrogram.n_fft,
        n_mels=args.model.spectrogram.n_mels,
        hop_length=args.model.spectrogram.hop_length,
        f_min=args.model.spectrogram.f_min,
        f_max=args.model.spectrogram.f_max,
        pad_mode=args.model.spectrogram.pad_mode,
        rhythm_weight=args.data.rhythm_weight,
        rhythm_token_start=tokenizer.event_start[EventType.TIME_SHIFT],
        rhythm_token_end=tokenizer.event_end[EventType.TIME_SHIFT],
        label_smoothing=args.data.label_smoothing,
        src_seq_len=args.data.src_seq_len,
        tgt_seq_len=args.data.tgt_seq_len,
        rope_scaling=args.model.rope_scaling,
        deterministic_flash_attn=args.model.deterministic_flash_attn,
        attention_bias=args.model.attention_bias,
        global_attn_every_n_layers=args.model.global_attn_every_n_layers,
        local_attention=args.model.local_attention,
        local_rope_theta=args.model.local_rope_theta,
        global_rope_theta=args.model.global_rope_theta,
        pad_token_id=tokenizer.pad_id,
        bos_token_id=tokenizer.sos_id,
        eos_token_id=tokenizer.eos_id,
        decoder_start_token_id=tokenizer.sos_id,
        max_length=args.data.tgt_seq_len,
        dtype=dtype,
        attn_implementation=attn_implementation,
    )


def _get_model(
        args: TrainConfig,
        tokenizer: Tokenizer,
        dtype: torch.dtype,
        attn_implementation: str,
) -> Mapperatorinator:
    model = Mapperatorinator(_get_model_config(
        args,
        tokenizer,
        dtype,
        attn_implementation,
    ))
    return model


def _precision_to_dtype(precision: str) -> torch.dtype:
    if precision == "fp32":
        return torch.float32
    elif precision == "fp16":
        return torch.float16
    elif precision == "bf16":
        return torch.bfloat16
    elif precision == "amp":
        return torch.float32  # Handled separately with autocast
    else:
        raise ValueError(f"Unsupported precision: {precision}")


def _normalize_ckpt_path(ckpt_path: str | Path | None) -> str | Path | None:
    if not ckpt_path:
        return None

    path = Path(ckpt_path)
    return path if path.exists() else str(ckpt_path)


def _is_local_custom_checkpoint(ckpt_path: str | Path | None) -> bool:
    return isinstance(ckpt_path, Path) and (ckpt_path / "pytorch_model.bin").exists() and (ckpt_path / "custom_checkpoint_0.pkl").exists()


def _normalize_ckpt_subfolder(ckpt_subfolder: str | None) -> str:
    if not ckpt_subfolder:
        return ""
    return ckpt_subfolder.strip().replace("\\", "/").strip("/")


def _normalize_ckpt_subfolders(ckpt_subfolders: list[str] | None) -> list[str] | None:
    if ckpt_subfolders is None:
        return None
    return sorted({_normalize_ckpt_subfolder(ckpt_subfolder) for ckpt_subfolder in ckpt_subfolders})


def get_lora_checkpoint_metadata(args: TrainConfig) -> dict:
    return {
        "format_version": 1,
        "ckpt_subfolders": _normalize_ckpt_subfolders(args.lora_metadata.ckpt_subfolders),
    }


def save_lora_checkpoint_metadata(output_dir: str | Path, args: TrainConfig) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / LORA_METADATA_FILENAME
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(get_lora_checkpoint_metadata(args), f, indent=2, sort_keys=True)
        f.write("\n")
    return metadata_path


def load_lora_checkpoint_metadata(lora_path: str | Path | None) -> dict | None:
    lora_path = _normalize_ckpt_path(lora_path)
    if not lora_path:
        return None

    if isinstance(lora_path, Path):
        metadata_path = lora_path / LORA_METADATA_FILENAME
        if not metadata_path.is_file():
            return None
    else:
        try:
            metadata_path = cached_file(
                lora_path,
                LORA_METADATA_FILENAME,
                _raise_exceptions_for_gated_repo=False,
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_connection_errors=False,
            )
        except Exception:
            metadata_path = None

        if metadata_path is None:
            return None

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: Failed to read LoRA metadata from {metadata_path}: {exc}")
        return None

    ckpt_subfolders = metadata.get("ckpt_subfolders")
    if ckpt_subfolders is not None:
        if not isinstance(ckpt_subfolders, list) or not all(isinstance(item, str) for item in ckpt_subfolders):
            print(f"Warning: Invalid LoRA checkpoint subfolder metadata in {metadata_path}: {ckpt_subfolders}")
            return None
        metadata["ckpt_subfolders"] = _normalize_ckpt_subfolders(ckpt_subfolders)
    else:
        metadata["ckpt_subfolders"] = None

    return metadata


def get_model_checkpoint_subfolder(ckpt_path: str | Path | None, ckpt_subfolder: str | None = None) -> str:
    if ckpt_subfolder:
        return _normalize_ckpt_subfolder(ckpt_subfolder)

    if isinstance(ckpt_path, Path):
        if _GAMEMODE_SUBFOLDER_PATTERN.fullmatch(ckpt_path.name):
            return ckpt_path.name
        return ""

    if isinstance(ckpt_path, str):
        for part in ckpt_path.replace("\\", "/").split("/"):
            if _GAMEMODE_SUBFOLDER_PATTERN.fullmatch(part):
                return part

    return ""


def resolve_compatible_lora_path(
        lora_path: str | Path | None,
        *,
        ckpt_subfolder: str | None = None,
        verbose: bool = True,
) -> tuple[str | Path | None, dict | None]:
    lora_path = _normalize_ckpt_path(lora_path)
    if not lora_path:
        return None, None

    metadata = load_lora_checkpoint_metadata(lora_path)
    if metadata is None:
        return lora_path, None

    compatible_ckpt_subfolders = metadata.get("ckpt_subfolders")
    ckpt_subfolder = _normalize_ckpt_subfolder(ckpt_subfolder)
    if compatible_ckpt_subfolders is None:
        return lora_path, metadata

    if compatible_ckpt_subfolders is not None and ckpt_subfolder not in compatible_ckpt_subfolders:
        if verbose:
            print(
                f"Skipping LoRA {lora_path}: it supports checkpoint subfolders "
                f"{compatible_ckpt_subfolders}, not {repr(ckpt_subfolder)}."
            )
        return None, metadata

    return lora_path, metadata


def _format_model_source(ckpt_path: str | Path | None, subfolder: str | None = None) -> str:
    if not ckpt_path:
        return ""

    source = ckpt_path.as_posix() if isinstance(ckpt_path, Path) else str(ckpt_path)
    return f"{source}/{subfolder}" if subfolder else source


def resolve_model_checkpoint_path(
        ckpt_path: str | Path | None,
        gamemode: int | None = None,
        auto_select_gamemode_model: bool = True,
) -> tuple[str | Path | None, str | None]:
    ckpt_path = _normalize_ckpt_path(ckpt_path)
    if not ckpt_path or gamemode is None or not auto_select_gamemode_model:
        return ckpt_path, ""

    subfolder = f"gamemode={gamemode}"

    if isinstance(ckpt_path, Path):
        gamemode_path = ckpt_path / subfolder
        if gamemode_path.is_dir():
            return gamemode_path, None
        return ckpt_path, ""

    try:
        subdir_tokenizer = cached_file(
            ckpt_path,
            "tokenizer.json",
            subfolder=subfolder,
            _raise_exceptions_for_gated_repo=False,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
    except Exception:
        subdir_tokenizer = None

    if subdir_tokenizer is not None:
        return ckpt_path, subfolder

    return ckpt_path, ""


def load_model(ckpt_path: str | Path | None, train_args: TrainConfig, device, precision: str = "fp32", attn_implementation: str = "sdpa",
               eval_mode: bool = True, pickle_module=None, gamemode: int | None = None,
               auto_select_gamemode_model: bool = True):
    model_loader, tokenizer_loader = load_model_loaders(
        ckpt_path,
        train_args,
        device,
        precision,
        attn_implementation,
        eval_mode,
        pickle_module,
        gamemode=gamemode,
        auto_select_gamemode_model=auto_select_gamemode_model,
    )
    return model_loader(), tokenizer_loader()


def load_model_loaders(
        ckpt_path: str | Path | None,
        train_args: TrainConfig,
        device,
        precision: str = "fp32",
        attn_implementation: str = "sdpa",
        eval_mode: bool = True,
        pickle_module=None,
        lora_path=None,
        gamemode: int | None = None,
        auto_select_gamemode_model: bool = True,
):
    if not ckpt_path:
        if eval_mode:
            raise ValueError("Model path is empty.")
        else:
            print("No pretrained model path provided, training from scratch.")

    requested_ckpt_path = _normalize_ckpt_path(ckpt_path)
    ckpt_path, ckpt_subfolder = resolve_model_checkpoint_path(
        ckpt_path,
        gamemode=gamemode,
        auto_select_gamemode_model=auto_select_gamemode_model,
    )

    requested_source = _format_model_source(requested_ckpt_path)
    resolved_source = _format_model_source(ckpt_path, ckpt_subfolder)
    if requested_source and requested_source != resolved_source:
        print(f"Using gamemode-specific model checkpoint: {resolved_source}")

    lora_path, _ = resolve_compatible_lora_path(
        lora_path,
        ckpt_subfolder=get_model_checkpoint_subfolder(ckpt_path, ckpt_subfolder),
    )

    def tokenizer_loader():
        if not ckpt_path:
            tokenizer = get_tokenizer(train_args)
        elif not _is_local_custom_checkpoint(ckpt_path):
            tokenizer = Tokenizer.from_pretrained(
                ckpt_path.as_posix() if isinstance(ckpt_path, Path) else ckpt_path,
                subfolder=ckpt_subfolder,
            )
        else:
            tokenizer_state = torch.load(ckpt_path / "custom_checkpoint_0.pkl", pickle_module=pickle_module, weights_only=False)
            tokenizer = Tokenizer()
            tokenizer.load_state_dict(tokenizer_state)
        return tokenizer

    tokenizer = tokenizer_loader()

    def model_loader():
        dtype = _precision_to_dtype(precision)
        if not ckpt_path:
            model = _get_model(train_args, tokenizer, dtype=dtype, attn_implementation=attn_implementation)
            model.to(device=device, dtype=dtype)
        elif not _is_local_custom_checkpoint(ckpt_path):
            model = Mapperatorinator.from_pretrained(
                ckpt_path.as_posix() if isinstance(ckpt_path, Path) else ckpt_path,
                dtype=dtype,
                attn_implementation=attn_implementation,
                device_map=device,
                subfolder=ckpt_subfolder,
            )
            model.generation_config.disable_compile = True
        else:
            model_state = torch.load(ckpt_path / "pytorch_model.bin", weights_only=True)
            model = _get_model(train_args, tokenizer, dtype=dtype, attn_implementation=attn_implementation)
            model.load_state_dict(model_state)
            model.to(device=device, dtype=dtype)

        if lora_path is not None:
            try:
                from peft import PeftModel
            except ImportError:
                raise ImportError("Please install the 'peft' library to use LoRA fine-tuning.")
            model = PeftModel.from_pretrained(model, lora_path)
            model = model.merge_and_unload()
            if isinstance(lora_path, Path) and (lora_path / "fusion.json").is_file():
                from mapperatorinator.conditioning.auxiliary import load_fusion
                load_fusion(model, lora_path)
            if isinstance(lora_path, Path):
                from mapperatorinator.conditioning.difficulty import load_diff_cond, load_diff_params_predictor
                if load_diff_cond(model, lora_path, trainable=False):
                    print(f"Loaded difficulty conditioner from {lora_path}")
                predictor = load_diff_params_predictor(lora_path, device=device)
                if predictor is not None:
                    model.diff_params_predictor = predictor
                    print(f"Loaded difficulty parameter predictor from {lora_path}")
            print(f"Loaded LoRA weights from {lora_path}")

        if eval_mode:
            model.eval()

        print(f"Model loaded: {resolved_source} on device {device}")
        return model

    return model_loader, tokenizer_loader


def get_tokenizer(args: TrainConfig) -> Tokenizer:
    return Tokenizer(args)


