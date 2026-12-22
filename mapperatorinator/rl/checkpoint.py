"""LoRA adapter checkpoints: auxiliary-encoder resolution, model setup / resume, saving and optimizer restore."""
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from mapperatorinator.conditioning.auxiliary import Features, Fusion, SOURCES, load_fusion, read_fusion_sources
from mapperatorinator.conditioning.difficulty import DifficultyConditioner, has_diff_cond, load_diff_cond
from mapperatorinator.model.loading import load_model_loaders, save_lora_checkpoint_metadata
from mapperatorinator.rl.grpo import clear_grpo_graph_cache, load_training_state, save_training_state, set_optimizer_lrs

ABLATION_VARIANTS = ("decoder_only", "parakeet", "muscriptor", "stems", "both", "all")


def aux_names(aux):
    if not aux:
        return []
    if isinstance(aux, (list, tuple)):
        tokens = [str(item).strip().lower() for item in aux if str(item).strip()]
    else:
        tokens = [part.strip().lower() for part in str(aux).split(",") if part.strip()]
    resolved = []
    for token in tokens:
        if token == "both":
            for n in ("parakeet", "muscriptor"):
                if n not in resolved:
                    resolved.append(n)
        elif token == "song_all":
            for n in ("song_stems", "song_topline", "song_vocal"):
                if n not in resolved:
                    resolved.append(n)
        elif token == "all":
            for n in SOURCES:
                if n not in resolved:
                    resolved.append(n)
        elif token in SOURCES:
            if token not in resolved:
                resolved.append(token)
        else:
            valid = ", ".join([*SOURCES, "both", "song_all", "all"])
            raise ValueError(f"Unknown auxiliary encoder {token!r} (valid: {valid}, or comma-separated)")
    return resolved

def resolve_aux(spec, resume=None, *, allow_new=True):
    """Merge --aux with the fusion encoders saved in a --resume checkpoint (checkpoint order first).

    With `allow_new`, encoders beyond the checkpoint's are added as fresh zero-init branches;
    otherwise the requested set must match the checkpoint exactly.
    """
    requested = aux_names(spec)
    resumed = read_fusion_sources(resume) if resume is not None else None
    if resumed is None:
        return requested
    compatible = set(resumed) <= set(requested) if allow_new else set(resumed) == set(requested)
    if requested and not compatible:
        raise ValueError(f"--aux {spec} conflicts with checkpoint fusion encoders {resumed}")
    return list(resumed) + [n for n in requested if n not in resumed]

def variant_aux(variant):
    """Auxiliary encoders for a training ablation variant (each variant freezes the V32 encoder)."""
    return [] if variant == "decoder_only" else aux_names(variant)

def _cast_frozen_to_bf16(model, device):
    """Keep trainable adapters/fusion in FP32 while casting frozen base weights to native BF16 on CUDA."""
    if torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported():
        for p in model.parameters():
            if not p.requires_grad and p.is_floating_point():
                p.data = p.data.to(torch.bfloat16)


def load_or_init_model(
    base,
    args,
    *,
    names,
    decoder_only,
    device,
    resume=None,
    use_diff_cond=False,
    fusion_proj="linear",
    lora_scope="attn",
):
    """Attach fresh or resumed LoRA + optional auxiliary fusion / diff_cond to a loaded base model."""
    def check_frozen_encoder(component):
        if any(".encoder." in n for n, p in model.named_parameters() if p.requires_grad):
            raise ValueError(f"Cannot attach {component} to a resumed adapter that trains V32 encoder weights")

    state = None
    if resume is not None:
        resume = Path(resume)
        resumed_aux = read_fusion_sources(resume)
        added_aux = []
        if resumed_aux is not None:
            if names:
                if not set(resumed_aux).issubset(set(names)):
                    raise ValueError(
                        f"Checkpoint fusion encoders {resumed_aux} do not match requested --aux {names}"
                    )
                added_aux = [n for n in names if n not in resumed_aux]
                names = list(resumed_aux) + added_aux
            else:
                names = list(resumed_aux)
        model = PeftModel.from_pretrained(base, resume, is_trainable=True)
        if resumed_aux is not None:
            load_fusion(model, resume, trainable=True)
            if fusion_proj == "temporal":
                model.audio_fusion.enable_temporal()
            for new_name in added_aux:
                model.audio_fusion.add_source(new_name)
        elif names:
            check_frozen_encoder("auxiliary fusion")
            model.audio_fusion = Fusion(names, base.config.hidden_size, proj_type=fusion_proj).to(device)
        if has_diff_cond(resume):
            load_diff_cond(model, resume, trainable=True)
        elif use_diff_cond:
            check_frozen_encoder("diff_cond")
            model.diff_cond = DifficultyConditioner(base.config.hidden_size).to(device)
        model.eval()
        _cast_frozen_to_bf16(model, device)
        state = load_training_state(resume)
        return model, names, state

    lora_cfg = dict(args.lora)
    if names or decoder_only or use_diff_cond or lora_scope == "decoder_all":
        # The same frozen V32 encoder state is shared by policy and reference.
        modules = "Wq|Wkv|Wqkv|Wo|fc1|fc2" if lora_scope == "decoder_all" else "Wq|Wkv|Wqkv|Wo"
        lora_cfg["target_modules"] = rf".*\.decoder\..*\.({modules})"
    model = get_peft_model(base, LoraConfig(**lora_cfg))
    if names:
        model.audio_fusion = Fusion(names, base.config.hidden_size, proj_type=fusion_proj).to(device)
    if use_diff_cond:
        model.diff_cond = DifficultyConditioner(base.config.hidden_size).to(device)
    model.eval()
    _cast_frozen_to_bf16(model, device)
    return model, names, state

def restore_optimizer(optimizer, state, *, lr, proj_lr, gate_lr):
    """Restore saved AdamW moments when compatible, then enforce current CLI learning rates."""
    if state is None or "optimizer" not in state:
        return False
    try:
        optimizer.load_state_dict(state["optimizer"])
    except (ValueError, KeyError) as error:
        print(f"Warning: starting fresh optimizer state ({error})", flush=True)
        return False
    set_optimizer_lrs(optimizer, lr=lr, proj_lr=proj_lr, gate_lr=gate_lr)
    return True

def append_metrics(output, records):
    if not records:
        return
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    records.clear()

def save_adapter(output, model, args, *, names, diff_params_predictor=None):
    """Write LoRA weights, fusion / diff_cond / difficulty predictor modules, and inference metadata."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, save_embedding_layers=False)  # embeddings are never trained; "auto" probes the hub
    if names and hasattr(model, "audio_fusion"):
        model.audio_fusion.save(output)
    if hasattr(model, "diff_cond"):
        model.diff_cond.save(output)
    if diff_params_predictor is not None:
        diff_params_predictor.save(output)
    save_lora_checkpoint_metadata(output, args)

def save_checkpoint(
    output,
    model,
    optimizer,
    args,
    *,
    groups,
    updates,
    seed,
    names,
    generator,
    pending_metrics,
    diff_params_predictor=None,
    best_grpo_reward=None,
    best_sft_nll=None,
):
    save_adapter(output, model, args, names=names, diff_params_predictor=diff_params_predictor)
    save_training_state(
        output,
        optimizer=optimizer,
        groups=groups,
        updates=updates,
        seed=seed,
        aux=names,
        generator=generator,
        best_grpo_reward=best_grpo_reward,
        best_sft_nll=best_sft_nll,
    )
    append_metrics(output, pending_metrics)

def unwrap_base_model(model):
    """Strip LoRA adapters, auxiliary fusion, and diff_cond so the base model can be reused cleanly."""
    clear_grpo_graph_cache(model)
    for attr in ("audio_fusion", "diff_cond", "diff_params_predictor"):
        if hasattr(model, attr):
            delattr(model, attr)
    base = model.unload() if hasattr(model, "unload") else model
    for attr in ("audio_fusion", "diff_cond", "diff_params_predictor", "peft_config", "_hf_peft_config_loaded"):
        if attr in vars(base) or attr in getattr(base, "_modules", {}):
            delattr(base, attr)
    base.eval()
    return base


def checkpoint_aux(opts, resume):
    """Auxiliary encoders for sampling / DPO: exactly the checkpoint's, or --aux without one."""
    try:
        return resolve_aux(opts.aux, resume, allow_new=False)
    except ValueError as error:
        raise SystemExit(str(error)) from error

def load_v32(args, opts, names):
    features = Features(names, opts.cache, require_cached=opts.cached_only)
    model_loader, tokenizer_loader = load_model_loaders(
        args.pretrained_path,
        args,
        device=torch.device(opts.device),
        attn_implementation="sdpa",
        gamemode=0,
    )
    return features, tokenizer_loader(), model_loader()
