"""Single-device V32 LoRA fine-tuning, evaluation, and ablation on short MAP continuations."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import queue
import random
from statistics import mean, pstdev
from tempfile import TemporaryDirectory
import threading

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader

from osuT5.auxiliary import Features, Fusion, SOURCES, load_fusion, read_fusion_sources
from osuT5.difficulty_params import (
    DifficultyConditioner,
    has_diff_cond,
    load_diff_cond,
    load_diff_params_predictor,
    train_diff_params_predictor,
)
from osuT5.grpo import (
    RefPolicySnapshot,
    build_optimizer,
    build_sft_optimizers,
    evaluate_ablation,
    evaluate_windows,
    format_eval_table,
    hits,
    is_rest_window,
    load_training_state,
    map_window,
    parameter_groups,
    rest_probe,
    reward_breakdown,
    sample,
    save_training_state,
    set_cosine_lrs,
    set_optimizer_lrs,
    sft_step,
    sft_window,
    update,
)
from osuT5.rosu_metrics import compute_window_metrics
from osuT5.utils import setup_args
from osuT5.utils.model_utils import get_dataset, load_model_loaders, save_lora_checkpoint_metadata
from osuT5.dataset.mmrs_dataset import BeatmapDatasetIterable
from osuT5.dataset.osu_parser import OsuParser

ABLATION_VARIANTS = ("decoder_only", "parakeet", "muscriptor", "stems", "both", "all")
DEFAULT_LAZER_RANKED_STATUSES = [1, 2, 3, 4]  # ranked, approved, qualified, loved
_STATUS_ALIASES = {
    "graveyard": [-2],
    "wip": [-1],
    "pending": [0],
    "ranked": [1],
    "approved": [2],
    "qualified": [3],
    "loved": [4],
    "rql": [1, 2, 3, 4],
}


def parse_ranked_statuses(spec):
    """Parse --ranked-statuses into a list of osu! status ints, or None for all statuses."""
    if spec is None:
        return None
    text = str(spec).strip().lower()
    if not text or text in ("all", "any", "none"):
        return None
    statuses = []
    for raw in text.split(","):
        token = raw.strip()
        if not token:
            continue
        if token in _STATUS_ALIASES:
            statuses.extend(_STATUS_ALIASES[token])
        else:
            try:
                statuses.append(int(token))
            except ValueError as error:
                raise ValueError(
                    f"Invalid status {raw!r} in --ranked-statuses "
                    "(use integers like 1,2,3,4, names like ranked,qualified,loved, or 'all')"
                ) from error
    if not statuses:
        return None
    return sorted(set(statuses))


def resolve_ranked_statuses(spec, *, is_lazer=False):
    """Resolve effective ranked_statuses list (lazer defaults to Ranked/Approved/Qualified/Loved)."""
    if spec is None:
        return list(DEFAULT_LAZER_RANKED_STATUSES) if is_lazer else None
    return parse_ranked_statuses(spec)


def config(dataset, tracks, device, *, eval_start=0, eval_end=0, seed=None, cycle_length=16):
    root = Path(__file__).resolve().parents[1] / "configs/train"
    with initialize_config_dir(config_dir=str(root), version_base="1.1"):
        args = OmegaConf.to_object(compose(config_name="lora_v32"))
    args.device = "gpu" if device == "cuda" else "cpu"
    resolved = str(dataset.resolve())
    args.data.train_dataset_path = resolved
    args.data.train_dataset_start = 0
    args.data.train_dataset_end = tracks
    args.data.test_dataset_path = resolved
    args.data.test_dataset_start = eval_start
    args.data.test_dataset_end = eval_end
    args.data.cycle_length = max(1, min(cycle_length, tracks))
    args.data.timing_random_offset = args.data.timing_random_offset_2 = 0
    args.data.snapping_random_prob = 0
    # The reference must be the unmodified checkpoint, even with adapters disabled.
    args.lora.update(init_lora_weights=True, lora_dropout=0.0)
    if seed is not None:
        args.seed = seed
    return args


def rate(notes):
    print("Candidate (time in ms, x, y, type):", [(h.ms, h.x, h.y, h.kind) for h in notes])
    while True:
        value = input("Preference [0-5]: ").strip()
        if value in ("0", "1", "2", "3", "4", "5"):
            return int(value) / 5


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
        elif token == "all":
            for n in SOURCES:
                if n not in resolved:
                    resolved.append(n)
        elif token in SOURCES:
            if token not in resolved:
                resolved.append(token)
        else:
            valid = ", ".join([*SOURCES, "both", "all"])
            raise ValueError(f"Unknown auxiliary encoder {token!r} (valid: {valid}, or comma-separated)")
    return resolved


def variant_spec(variant):
    if variant == "decoder_only":
        return [], True
    return aux_names(variant), True


def _cuda_bf16_ctx(device):
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def prefetch_batches(iterable, maxsize=6):
    """Overlap CPU MP3 decoding + beatmap parsing with GPU compute while preserving exact order."""
    q = queue.Queue(maxsize=max(1, int(maxsize)))
    stop = threading.Event()
    sentinel = object()

    def producer():
        try:
            for item in iterable:
                while not stop.is_set():
                    try:
                        q.put((True, item), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    break
        except BaseException as exc:
            if not stop.is_set():
                q.put((False, exc))
        finally:
            while not stop.is_set():
                try:
                    q.put((True, sentinel), timeout=0.1)
                    break
                except queue.Full:
                    continue

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    try:
        while True:
            ok, payload = q.get()
            if not ok:
                raise payload
            if payload is sentinel:
                break
            yield payload
    finally:
        stop.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        thread.join(timeout=1.0)


def limit_windows_per_map(dataset, max_windows_per_map: int):
    """Wrap MMRSDataset so each beatmap yields at most N randomly sampled windows per pass.

    This prevents long songs / large mapsets from saturating training with hundreds of
    consecutive windows from the first `cycle_length` tracks before ever visiting the rest
    of the library.
    """
    if not max_windows_per_map or max_windows_per_map <= 0:
        return dataset

    class _BalancedBeatmapIterable(BeatmapDatasetIterable):
        def _get_next_beatmap(self, audio_samples, i, beatmap_metadata, set_metadata, speed, flip=(False, False)):
            seqs = list(super()._get_next_beatmap(audio_samples, i, beatmap_metadata, set_metadata, speed, flip))
            if len(seqs) <= max_windows_per_map:
                yield from seqs
                return
            chosen = sorted(random.sample(range(len(seqs)), max_windows_per_map))
            for idx in chosen:
                yield seqs[idx]

    def _factory(metadata):
        return _BalancedBeatmapIterable(
            metadata,
            dataset.args,
            dataset.path,
            dataset.parser,
            dataset.tokenizer,
            dataset.test,
            dataset.shared,
            dataset.sample_weights,
        )

    dataset._iterable_factory = _factory
    return dataset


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
            for new_name in added_aux:
                model.audio_fusion.add_source(new_name)
        elif names:
            if any(".encoder." in n for n, p in model.named_parameters() if p.requires_grad):
                raise ValueError(
                    "Cannot attach auxiliary fusion to a resumed adapter that trains V32 encoder weights"
                )
            model.audio_fusion = Fusion(names, base.config.hidden_size, proj_type=fusion_proj).to(device)
        if has_diff_cond(resume):
            load_diff_cond(model, resume, trainable=True)
        elif use_diff_cond:
            if any(".encoder." in n for n, p in model.named_parameters() if p.requires_grad):
                raise ValueError(
                    "Cannot attach diff_cond to a resumed adapter that trains V32 encoder weights"
                )
            model.diff_cond = DifficultyConditioner(base.config.hidden_size).to(device)
        model.eval()
        state = load_training_state(resume)
        return model, names, state

    lora_cfg = dict(args.lora)
    if names or decoder_only or use_diff_cond or lora_scope == "decoder_all":
        # The same frozen V32 encoder state is shared by policy and reference.
        if lora_scope == "decoder_all":
            lora_cfg["target_modules"] = r".*\.decoder\..*\.(Wq|Wkv|Wqkv|Wo|fc1|fc2)"
        else:
            lora_cfg["target_modules"] = r".*\.decoder\..*\.(Wq|Wkv|Wqkv|Wo)"
    model = get_peft_model(base, LoraConfig(**lora_cfg))
    if names:
        model.audio_fusion = Fusion(names, base.config.hidden_size, proj_type=fusion_proj).to(device)
    if use_diff_cond:
        model.diff_cond = DifficultyConditioner(base.config.hidden_size).to(device)
    model.eval()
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
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    if names and hasattr(model, "audio_fusion"):
        model.audio_fusion.save(output)
    if hasattr(model, "diff_cond"):
        model.diff_cond.save(output)
    if diff_params_predictor is not None:
        diff_params_predictor.save(output)
    save_lora_checkpoint_metadata(output, args)
    save_training_state(
        output,
        optimizer=optimizer,
        groups=groups,
        updates=updates,
        seed=seed,
        aux=names,
        generator=generator,
    )
    append_metrics(output, pending_metrics)


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp, path)


def collect_eval_windows(
    dataset,
    tokenizer,
    args,
    *,
    max_windows,
    tokens,
    device,
    base_encoder=None,
    features=None,
    precompute=False,
):
    windows = []
    count = 0

    def record_batch(batch):
        nonlocal count
        window = map_window(batch, tokenizer, tokens)
        if window is None:
            return False
        prefix, conditions, target = window
        reference, _ = hits(target, tokenizer, args.data)
        if len(reference) < 2:
            return False
        if precompute:
            if features is not None and features.names:
                features(conditions["frames"].to(device))
            count += 1
            print(f"Cached eval window {count}", flush=True)
            return True
        prefix = prefix.to(device)
        target_sr = (
            float(conditions["difficulty"].reshape(-1)[0].item())
            if "difficulty" in conditions
            else None
        )
        conditions = {k: v.to(device) for k, v in conditions.items()}
        if base_encoder is not None:
            auxiliary = features(conditions["frames"]) if (features is not None and features.names) else None
            diff_params = conditions.get("diff_params")
            enc_inputs = {k: v for k, v in conditions.items() if k != "diff_params"}
            with torch.no_grad(), _cuda_bf16_ctx(device):
                encoded = base_encoder(**enc_inputs, return_dict=True)
            cond = {"encoder_outputs": encoded}
            if auxiliary is not None:
                cond["aux_features"] = auxiliary
            if diff_params is not None:
                cond["diff_params"] = diff_params
            if target_sr is not None:
                cond["target_sr"] = target_sr
        else:
            cond = conditions
            if target_sr is not None:
                cond["target_sr"] = target_sr
        windows.append((prefix, cond, target, reference))
        count += 1
        return True

    if hasattr(dataset, "start") and hasattr(dataset, "end") and dataset.end - dataset.start > 1:
        # Spread held-out windows evenly across distinct tracks instead of exhausting the first song.
        orig_start, orig_end = dataset.start, dataset.end
        num_tracks = orig_end - orig_start
        per_track = max(1, (max_windows + num_tracks - 1) // num_tracks)
        try:
            for track_idx in range(orig_start, orig_end):
                dataset.start = track_idx
                dataset.end = track_idx + 1
                taken = 0
                for batch in DataLoader(dataset, batch_size=1):
                    if record_batch(batch):
                        taken += 1
                        if count >= max_windows or taken >= per_track:
                            break
                if count >= max_windows:
                    break
        finally:
            dataset.start, dataset.end = orig_start, orig_end
    else:
        for batch in DataLoader(dataset, batch_size=1):
            if record_batch(batch) and count >= max_windows:
                break
    return count if precompute else windows


def collect_rest_probe(dataset, tokenizer, args, *, max_each):
    """Held-out (decoder_input_ids, raw conditions, is_rest) windows for the rest probe.

    Takes up to ``max_each`` rest windows (human map left empty) and as many normally mapped
    windows, at most one mapped window per track so the comparison spans many songs.
    """
    items = []
    n_rest = n_mapped = 0
    orig_start, orig_end = dataset.start, dataset.end
    try:
        for track_idx in range(orig_start, orig_end):
            dataset.start, dataset.end = track_idx, track_idx + 1
            mapped_from_track = 0
            for batch in DataLoader(dataset, batch_size=1):
                rest_window = is_rest_window(batch, tokenizer, args.data)
                if rest_window and n_rest >= max_each:
                    continue
                if not rest_window and (n_mapped >= max_each or mapped_from_track >= 1):
                    continue
                if not rest_window and map_window(batch, tokenizer, len(batch["labels"][0])) is None:
                    continue
                sft_ex = sft_window(batch)
                if sft_ex is None:
                    continue
                ids, _, conditions = sft_ex
                items.append((ids, conditions, rest_window))
                if rest_window:
                    n_rest += 1
                else:
                    n_mapped += 1
                    mapped_from_track += 1
                if n_rest >= max_each and n_mapped >= max_each:
                    return items
    finally:
        dataset.start, dataset.end = orig_start, orig_end
    return items


def filter_eval_windows(windows, names):
    """Project shared eval windows down to a specific variant's auxiliary feature subset."""
    filtered = []
    for prefix, conditions, target, reference in windows:
        if names:
            cond = {
                "encoder_outputs": conditions["encoder_outputs"],
                "aux_features": {n: conditions["aux_features"][n] for n in names},
            }
            if "diff_params" in conditions:
                cond["diff_params"] = conditions["diff_params"]
            if "target_sr" in conditions:
                cond["target_sr"] = conditions["target_sr"]
        elif "encoder_outputs" in conditions:
            cond = {"encoder_outputs": conditions["encoder_outputs"]}
            if "diff_params" in conditions:
                cond["diff_params"] = conditions["diff_params"]
            if "target_sr" in conditions:
                cond["target_sr"] = conditions["target_sr"]
        else:
            cond = conditions
        filtered.append((prefix, cond, target, reference))
    return filtered


def format_step_log(group, metrics, scores, has_fusion):
    reward_str = ", ".join(f"{s:.3f}" for s in scores)
    parts = [
        f"group={group}",
        f"updated={metrics.updated}",
        f"reward={mean(scores):.4f} [{reward_str}]",
    ]
    if metrics.updated:
        parts.append(f"kl={metrics.kl:.5f}")
        if has_fusion:
            parts.append(
                f"grad={metrics.grad_norm:.3f} "
                f"(lora={metrics.lora_grad_norm:.3f} proj={metrics.proj_grad_norm:.3f} gate={metrics.gate_grad_norm:.3f})"
            )
        else:
            parts.append(f"grad={metrics.grad_norm:.3f}")
        parts.append(f"clip={metrics.clip_frac:.2f}")
    if metrics.gates:
        gate_str = ", ".join(f"{k}: {v:.5f}" for k, v in metrics.gates.items())
        parts.append(f"gates={{{gate_str}}}")
    return " ".join(parts)


def format_sft_log(step, total_steps, metrics, has_fusion):
    parts = [
        f"sft={step}/{total_steps}",
        f"loss={metrics.loss:.4f}",
        f"tokens={metrics.tokens}",
    ]
    if has_fusion:
        parts.append(
            f"grad={metrics.grad_norm:.3f} "
            f"(lora={metrics.lora_grad_norm:.3f} proj={metrics.proj_grad_norm:.3f} gate={metrics.gate_grad_norm:.3f})"
        )
    else:
        parts.append(f"grad={metrics.grad_norm:.3f}")
    if metrics.gates:
        gate_str = ", ".join(f"{k}: {v:.5f}" for k, v in metrics.gates.items())
        parts.append(f"gates={{{gate_str}}}")
    return " ".join(parts)


def run_training(
    *,
    base,
    tokenizer,
    args,
    opts,
    names,
    decoder_only,
    output,
    features,
    eval_windows=None,
    resume=None,
    ablate_eval=False,
    use_diff_cond=False,
    diff_params_predictor=None,
    rest_probe_items=None,
):
    model, names, state = load_or_init_model(
        base,
        args,
        names=names,
        decoder_only=decoder_only,
        device=opts.device,
        resume=resume,
        use_diff_cond=use_diff_cond,
        fusion_proj="mlp" if getattr(opts, "fusion_mlp", False) else "linear",
        lora_scope=getattr(opts, "lora_scope", "attn"),
    )
    has_extra_cond = bool(names) or hasattr(model, "diff_cond")
    optimizer = build_optimizer(model, lr=opts.lr, proj_lr=opts.proj_lr, gate_lr=opts.gate_lr)
    start_groups = int(state.get("groups", 0)) if state else 0
    start_updates = int(state.get("updates", 0)) if state else 0
    resumed_opt = restore_optimizer(
        optimizer, state, lr=opts.lr, proj_lr=opts.proj_lr, gate_lr=opts.gate_lr
    )
    if resume is not None:
        print(
            f"Resumed adapter from {resume} "
            f"(prior_groups={start_groups}, prior_updates={start_updates}, optimizer_restored={resumed_opt})",
            flush=True,
        )

    # Reproduce the same shuffled, augmented windows as the precompute pass.
    setup_args(args)
    generator = torch.Generator(device=opts.device).manual_seed(args.seed)
    if state is not None and state.get("generator_state") is not None and opts.seed is None:
        generator.set_state(state["generator_state"])

    skip_windows = (
        opts.skip_groups
        if opts.skip_groups is not None
        else (start_groups if (state is not None and opts.seed is None) else 0)
    )

    dataset = get_dataset(args, test=False, parser=OsuParser(args, tokenizer), tokenizer=tokenizer)
    dataset.end = min(dataset.end, dataset.metadata.index.get_level_values(0).nunique())
    if not dataset.end:
        raise ValueError("Empty MMRS dataset")
    limit_windows_per_map(dataset, getattr(opts, "windows_per_map", 0))

    pending_metrics = []
    checkpoint_written = output.exists()

    def prepare_conditions(conditions):
        """Move window conditions to the device and run the frozen encoder + aux features once."""
        conditions = {k: v.to(opts.device, non_blocking=True) for k, v in conditions.items()}
        if not (has_extra_cond or decoder_only):
            return conditions
        auxiliary = features(conditions["frames"]) if names else None
        diff_params = conditions.get("diff_params")
        enc_inputs = {k: v for k, v in conditions.items() if k != "diff_params"}
        with torch.no_grad(), _cuda_bf16_ctx(opts.device):
            encoded = base.get_encoder()(**enc_inputs, return_dict=True)
        prepared = {"encoder_outputs": encoded}
        if auxiliary is not None:
            prepared["aux_features"] = auxiliary
        if diff_params is not None:
            prepared["diff_params"] = diff_params
        return prepared

    prepared_rest_items = None

    def run_rest_probe():
        nonlocal prepared_rest_items
        if not rest_probe_items:
            return None
        if prepared_rest_items is None:
            prepared_rest_items = [
                (ids.to(opts.device), prepare_conditions(cond), rest_window)
                for ids, cond, rest_window in rest_probe_items
            ]
        return {
            "base": rest_probe(model, prepared_rest_items, tokenizer, disable_adapter=True),
            "policy": rest_probe(model, prepared_rest_items, tokenizer),
        }

    def format_rest_probe(probe):
        def fmt(v):
            return "n/a" if v is None else f"{v:.3f}"
        b, q = probe["base"], probe["policy"]
        return (
            f"Rest probe (P[empty map], {q['rest_windows']} rest / {q['normal_windows']} mapped held-out windows): "
            f"rest_p base={fmt(b['rest_p'])} policy={fmt(q['rest_p'])} | "
            f"false_rest_p base={fmt(b['false_rest_p'])} policy={fmt(q['false_rest_p'])}"
        )

    def run_eval(step_label, *, phase="grpo"):
        if not eval_windows:
            return None
        if ablate_eval and has_extra_cond:
            results = evaluate_ablation(
                model,
                eval_windows,
                tokenizer,
                args.data,
                samples_per_window=opts.eval_samples,
                seed=args.seed,
            )
        else:
            ref_cache = []
            base_res = evaluate_windows(
                model,
                eval_windows,
                tokenizer,
                args.data,
                samples_per_window=opts.eval_samples,
                seed=args.seed,
                disable_adapter=True,
                collect_ref_log_probs=ref_cache,
            )
            policy_res = evaluate_windows(
                model,
                eval_windows,
                tokenizer,
                args.data,
                samples_per_window=opts.eval_samples,
                seed=args.seed,
                disable_adapter=False,
                ref_log_probs=ref_cache,
            )
            base_res["reward_delta"] = 0.0
            base_res["nll_delta"] = 0.0
            policy_res["reward_delta"] = policy_res["reward"] - base_res["reward"]
            policy_res["nll_delta"] = policy_res["nll"] - base_res["nll"]
            results = {"base": base_res, "policy": policy_res}
        print(f"\nHeld-out eval @ {phase}={step_label}:\n{format_eval_table(results)}\n", flush=True)
        probe = run_rest_probe()
        if probe is not None:
            results["rest_probe"] = probe
            print(format_rest_probe(probe) + "\n", flush=True)
        pending_metrics.append({"type": "eval", "phase": phase, "group": step_label, "results": results})
        if checkpoint_written:
            append_metrics(output, pending_metrics)
        return results

    sft_completed = 0
    sft_eval = None
    best_sft_nll = float("inf")
    interrupted = False

    def maybe_save_best_sft(eval_res, step_num):
        nonlocal best_sft_nll
        if not eval_res:
            return
        key = "full" if "full" in eval_res else ("policy" if "policy" in eval_res else None)
        if key is None:
            return
        nll = eval_res[key].get("nll")
        if nll is not None and nll < best_sft_nll:
            best_sft_nll = nll
            best_dir = output / "best_sft"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            if names and hasattr(model, "audio_fusion"):
                model.audio_fusion.save(best_dir)
            if hasattr(model, "diff_cond"):
                model.diff_cond.save(best_dir)
            if diff_params_predictor is not None:
                diff_params_predictor.save(best_dir)
            save_lora_checkpoint_metadata(best_dir, args)
            print(
                f"Saved best SFT checkpoint at sft={step_num} ({key} nll={nll:.4f}) to {best_dir}",
                flush=True,
            )

    if opts.sft_steps > 0:
        if opts.sft_target == "fusion" and not has_extra_cond:
            print("Skipping fusion-only SFT warm-up (no auxiliary encoders or diff_cond active)", flush=True)
        else:
            print(
                f"Starting SFT warm-up: steps={opts.sft_steps}, accum={opts.sft_accum}, "
                f"target={opts.sft_target}, optim={opts.sft_optim}",
                flush=True,
            )
            lora_params_to_restore = []
            if opts.sft_target == "fusion":
                lora_params_to_restore, _, _ = parameter_groups(model)
                for param in lora_params_to_restore:
                    param.requires_grad_(False)
            try:
                sft_optimizers, sft_base_lrs = build_sft_optimizers(
                    model,
                    target=opts.sft_target,
                    optim=opts.sft_optim,
                    lr=opts.sft_lr,
                    proj_lr=opts.sft_proj_lr,
                    gate_lr=opts.sft_gate_lr,
                )
                examples = []
                sft_windows_seen = 0
                sft_rest_windows = 0
                while sft_completed < opts.sft_steps and not interrupted:
                    pass_usable = 0
                    for batch in prefetch_batches(DataLoader(dataset, batch_size=1), maxsize=6):
                        rest_window = is_rest_window(batch, tokenizer, args.data)
                        if rest_window and not opts.sft_rests:
                            continue
                        if not rest_window and map_window(batch, tokenizer, opts.tokens) is None:
                            continue
                        sft_ex = sft_window(batch)
                        if sft_ex is None:
                            continue
                        pass_usable += 1
                        sft_windows_seen += 1
                        sft_rest_windows += int(rest_window)
                        dec_in, labels, conditions = sft_ex
                        dec_in = dec_in.to(opts.device, non_blocking=True)
                        labels = labels.to(opts.device, non_blocking=True)
                        conditions = prepare_conditions(conditions)
                        examples.append((dec_in, labels, conditions))
                        if len(examples) < opts.sft_accum:
                            continue
                        set_cosine_lrs(sft_optimizers, sft_base_lrs, sft_completed, opts.sft_steps)
                        sft_metrics = sft_step(model, sft_optimizers, examples, tokenizer.pad_id)
                        examples.clear()
                        sft_completed += 1
                        pending_metrics.append({
                            "type": "sft",
                            "step": sft_completed,
                            **sft_metrics.to_dict(),
                        })
                        print(
                            format_sft_log(sft_completed, opts.sft_steps, sft_metrics, has_extra_cond)
                            + f" | rests={sft_rest_windows}/{sft_windows_seen}",
                            flush=True,
                        )
                        if checkpoint_written:
                            append_metrics(output, pending_metrics)
                        if opts.sft_eval_every > 0 and eval_windows and sft_completed % opts.sft_eval_every == 0 and sft_completed < opts.sft_steps:
                            mid_eval = run_eval(sft_completed, phase="sft")
                            maybe_save_best_sft(mid_eval, sft_completed)
                        if sft_completed >= opts.sft_steps:
                            break
                    if pass_usable == 0:
                        break
                if examples and sft_completed < opts.sft_steps and not interrupted:
                    set_cosine_lrs(sft_optimizers, sft_base_lrs, sft_completed, opts.sft_steps)
                    sft_metrics = sft_step(model, sft_optimizers, examples, tokenizer.pad_id)
                    examples.clear()
                    sft_completed += 1
                    pending_metrics.append({
                        "type": "sft",
                        "step": sft_completed,
                        **sft_metrics.to_dict(),
                    })
                    print(format_sft_log(sft_completed, opts.sft_steps, sft_metrics, has_extra_cond), flush=True)
            except KeyboardInterrupt:
                interrupted = True
                print("\nInterrupted during SFT warm-up; saving latest progress if available...", flush=True)
            finally:
                for param in lora_params_to_restore:
                    param.requires_grad_(True)
            if not interrupted and eval_windows and sft_completed > 0:
                sft_eval = run_eval(sft_completed, phase="sft")
                maybe_save_best_sft(sft_eval, sft_completed)

    if not interrupted and eval_windows and opts.eval_every > 0 and opts.steps > 0 and sft_eval is None:
        run_eval(start_groups)

    seen_usable = 0
    run_groups = 0
    run_updates = 0
    total_groups = start_groups
    total_updates = start_updates

    if opts.steps > 0 and not interrupted:
        kl_anchor_mode = getattr(opts, "kl_anchor", "auto")
        use_sft_anchor = (
            kl_anchor_mode == "sft"
            or (kl_anchor_mode == "auto" and (sft_completed > 0 or resume is not None))
        )
        ref_snapshot = RefPolicySnapshot(model) if use_sft_anchor else None
        print(
            f"Starting GRPO: steps={opts.steps}, beta={opts.beta}, "
            f"kl_anchor={'sft_snapshot' if ref_snapshot is not None else 'base_v32'}",
            flush=True,
        )
        # Reset deterministic window order for GRPO after any SFT warm-up passes.
        if sft_completed > 0:
            setup_args(args)
            dataset = get_dataset(args, test=False, parser=OsuParser(args, tokenizer), tokenizer=tokenizer)
            dataset.end = min(dataset.end, dataset.metadata.index.get_level_values(0).nunique())
            limit_windows_per_map(dataset, getattr(opts, "windows_per_map", 0))
        try:
            for batch in prefetch_batches(DataLoader(dataset, batch_size=1), maxsize=6):
                window = map_window(batch, tokenizer, opts.tokens)
                if window is None:
                    continue
                prefix, conditions, target = window
                reference, _ = hits(target, tokenizer, args.data)
                if len(reference) < 2:
                    continue
                if seen_usable < skip_windows:
                    seen_usable += 1
                    continue
                seen_usable += 1
                prefix = prefix.to(opts.device, non_blocking=True)
                target_sr = (
                    float(conditions["difficulty"].reshape(-1)[0].item())
                    if "difficulty" in conditions
                    else None
                )
                diff_params = conditions.get("diff_params")
                conditions = {k: v.to(opts.device, non_blocking=True) for k, v in conditions.items()}
                if has_extra_cond or decoder_only:
                    auxiliary = features(conditions["frames"]) if names else None
                    diff_params_dev = conditions.get("diff_params")
                    enc_inputs = {k: v for k, v in conditions.items() if k != "diff_params"}
                    with torch.no_grad(), _cuda_bf16_ctx(opts.device):
                        encoded = base.get_encoder()(**enc_inputs, return_dict=True)
                    conditions = {"encoder_outputs": encoded}
                    if auxiliary is not None:
                        conditions["aux_features"] = auxiliary
                    if diff_params_dev is not None:
                        conditions["diff_params"] = diff_params_dev
                ref_metrics = compute_window_metrics(reference, diff_params=diff_params)
                group = sample(model, prefix, conditions, tokenizer, opts.group, len(target), generator)
                scores = []
                breakdowns = []
                for actions in group:
                    notes, errors = hits(actions.tolist(), tokenizer, args.data)
                    breakdown = reward_breakdown(
                        notes,
                        errors,
                        reference,
                        diff_params=diff_params,
                        target_sr=target_sr,
                        ref_metrics=ref_metrics,
                    )
                    score = breakdown["total"]
                    if opts.rate:
                        score = .5 * (score + rate(notes))
                    scores.append(score)
                    breakdowns.append(breakdown)
                metrics = update(
                    model, optimizer, prefix, conditions, group, scores,
                    tokenizer.pad_id, opts.beta, opts.epochs,
                    ref_snapshot=ref_snapshot,
                )
                run_groups += 1
                total_groups = start_groups + run_groups
                if metrics.updated:
                    run_updates += 1
                    total_updates = start_updates + run_updates
                record = {
                    "type": "train",
                    "group": total_groups,
                    "rewards": scores,
                    "reward_mean": mean(scores),
                    "reward_max": max(scores),
                    "reward_std": pstdev(scores),
                    "timing": mean(b["timing"] for b in breakdowns),
                    "density": mean(b["density"] for b in breakdowns),
                    "flow": mean(b["flow"] for b in breakdowns),
                    "variety": mean(b["variety"] for b in breakdowns),
                    "sr": mean(b["sr"] for b in breakdowns),
                    "pp": mean(b["pp"] for b in breakdowns),
                    "sr_err": mean(b["sr_err"] for b in breakdowns),
                    "sr_abs_err": mean(b["sr_abs_err"] for b in breakdowns),
                    "pp_err": mean(b["pp_err"] for b in breakdowns),
                    "penalty": mean(b["penalty"] for b in breakdowns),
                    "valid_rate": mean(b["valid"] for b in breakdowns),
                    **metrics.to_dict(),
                }
                pending_metrics.append(record)
                print(format_step_log(total_groups, metrics, scores, has_extra_cond), flush=True)
                if checkpoint_written:
                    append_metrics(output, pending_metrics)
                if opts.save_every > 0 and run_groups % opts.save_every == 0 and run_groups < opts.steps and total_updates > 0:
                    save_checkpoint(
                        output, model, optimizer, args,
                        groups=total_groups, updates=total_updates, seed=args.seed,
                        names=names, generator=generator, pending_metrics=pending_metrics,
                        diff_params_predictor=diff_params_predictor,
                    )
                    checkpoint_written = True
                    print(f"Saved checkpoint at group={total_groups} to {output}", flush=True)
                if eval_windows and opts.eval_every > 0 and run_groups % opts.eval_every == 0 and run_groups < opts.steps:
                    run_eval(total_groups)
                if run_groups >= opts.steps:
                    break
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted; saving latest progress if available...", flush=True)

    final_eval = sft_eval
    if not interrupted and eval_windows and opts.steps > 0 and total_updates > 0:
        final_eval = run_eval(total_groups)

    if not total_updates and not sft_completed:
        raise SystemExit("No informative groups or SFT steps. Check the MMRS data or increase --tokens/--group.")

    save_checkpoint(
        output, model, optimizer, args,
        groups=total_groups, updates=total_updates, seed=args.seed,
        names=names, generator=generator, pending_metrics=pending_metrics,
        diff_params_predictor=diff_params_predictor,
    )
    if opts.steps == 0:
        print(f"Saved SFT-warmed adapter from {sft_completed} step(s) to {output}", flush=True)
    elif sft_completed > 0:
        print(
            f"Saved adapter from {sft_completed} SFT step(s) and {total_updates} informative group(s) to {output}",
            flush=True,
        )
    else:
        print(f"Saved adapter from {total_updates} informative groups to {output}", flush=True)
    return model, final_eval


def unwrap_base_model(model):
    """Strip LoRA adapters, auxiliary fusion, and diff_cond so the base model can be reused cleanly."""
    for attr in ("audio_fusion", "diff_cond", "diff_params_predictor"):
        if hasattr(model, attr):
            delattr(model, attr)
    base = model.unload() if hasattr(model, "unload") else model
    for attr in ("audio_fusion", "diff_cond", "diff_params_predictor", "peft_config", "_hf_peft_config_loaded"):
        if attr in vars(base) or attr in getattr(base, "_modules", {}):
            delattr(base, attr)
    base.eval()
    return base


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Local MMRS dataset or lazer root with --lazer")
    parser.add_argument("--lazer", action="store_true", help="Read a closed osu!lazer library")
    parser.add_argument(
        "--ranked-statuses",
        default=None,
        help="Comma-separated osu! statuses (e.g. 1,2,3,4 or ranked,qualified,loved, or 'all'; --lazer defaults to 1,2,3,4)",
    )
    parser.add_argument("--index-only", action="store_true", help="Refresh the lazer index without models")
    parser.add_argument("output", type=Path, nargs="?", help="Output directory for adapter or ablation suite")
    parser.add_argument(
        "--aux",
        default=None,
        help="Frozen auxiliary audio features (parakeet, muscriptor, stems, both, all, or comma-separated)",
    )
    parser.add_argument(
        "--fusion-mlp",
        action="store_true",
        help="Use 2-layer GELU MLP projections inside tanh(gate) for auxiliary audio fusion",
    )
    parser.add_argument(
        "--lora-scope",
        choices=["attn", "decoder_all"],
        default="attn",
        help="LoRA target modules (attn: decoder attention; decoder_all: decoder attention + FFN fc1/fc2)",
    )
    parser.add_argument("--diff-cond", action="store_true", help="Attach zero-init gated (CS, AR, OD, HP, SV) conditioning")
    parser.add_argument(
        "--train-diff-params",
        action="store_true",
        help="Train audio+SR -> (CS, AR, OD, HP, SV) predictor and save into the adapter directory",
    )
    parser.add_argument("--decoder-only", action="store_true", help="Freeze V32 encoder for a matched baseline")
    parser.add_argument("--cache", type=Path, help="Directory for per-window feature tensors")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--precompute", action="store_true", help="Populate cache without loading V32 weights")
    mode.add_argument("--cached-only", action="store_true", help="Fail on cache miss instead of loading encoders")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--tracks", type=int, default=10, help="Exclusive training dataset end index")
    parser.add_argument("--cycle-length", type=int, default=16, help="Interleaved training tracks per pass (1 = sequential)")
    parser.add_argument(
        "--windows-per-map",
        type=int,
        default=0,
        help="Cap random windows sampled per beatmap per pass (0 = all; use 1-2 to cover full libraries)",
    )
    parser.add_argument("--steps", type=int, default=10, help="Groups to run in this invocation, including ties")
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=2, help="Policy updates per rollout group")
    parser.add_argument("--lr", type=float, default=1e-5, help="V32 LoRA learning rate")
    parser.add_argument("--proj-lr", type=float, default=1e-4, help="Fusion projection learning rate")
    parser.add_argument("--gate-lr", type=float, default=1e-3, help="Fusion gate learning rate")
    parser.add_argument("--beta", type=float, default=.04, help="KL penalty")
    parser.add_argument(
        "--kl-anchor",
        choices=["auto", "sft", "base"],
        default="auto",
        help="GRPO KL reference policy (auto: SFT/resumed snapshot when available, else base V32)",
    )
    parser.add_argument(
        "--dt-augment",
        type=float,
        default=None,
        help="Override speed augmentation probability (0.0 keeps 1.0x auxiliary feature cache hits)",
    )
    parser.add_argument("--sft-steps", type=int, default=0, help="Supervised warm-up optimizer steps before GRPO")
    parser.add_argument("--sft-accum", type=int, default=4, help="Usable windows accumulated per SFT optimizer step")
    parser.add_argument(
        "--sft-target",
        choices=["fusion", "all"],
        default="fusion",
        help="Parameters trained during SFT warm-up (fusion only, or LoRA + fusion)",
    )
    parser.add_argument(
        "--sft-optim",
        choices=["adamw", "muon"],
        default="adamw",
        help="Optimizer for SFT warm-up (muon applies torch.optim.Muon to 2D matrices)",
    )
    parser.add_argument("--sft-lr", type=float, default=5e-5, help="LoRA learning rate during SFT (--sft-target all)")
    parser.add_argument("--sft-proj-lr", type=float, default=3e-4, help="Fusion projection learning rate during SFT")
    parser.add_argument("--sft-gate-lr", type=float, default=1e-3, help="Fusion gate learning rate during SFT")
    parser.add_argument("--sft-eval-every", type=int, default=0, help="Run held-out eval every N SFT steps (0 = end only)")
    parser.add_argument(
        "--sft-rests",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train on rest windows (breaks, intros, outros: <2 human objects) at their natural rate so the model learns where to leave the map empty",
    )
    parser.add_argument(
        "--eval-rest-windows",
        type=int,
        default=24,
        help="Held-out rest and mapped windows scored by the rest probe at every eval (0 = off)",
    )
    parser.add_argument("--rate", action="store_true", help="Blend manual ratings with automatic rewards")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--resume", type=Path, help="Existing adapter/checkpoint directory to resume or evaluate")
    parser.add_argument("--skip-groups", type=int, default=None, help="Usable windows to skip before training")
    parser.add_argument("--save-every", type=int, default=0, help="Save checkpoint every N groups (0 = end only)")
    parser.add_argument("--eval-tracks", type=int, default=0, help="Number of held-out tracks to evaluate")
    parser.add_argument("--eval-start", type=int, default=None, help="Held-out start track index (default: --tracks)")
    parser.add_argument("--eval-windows", type=int, default=16, help="Held-out map windows to evaluate")
    parser.add_argument("--eval-samples", type=int, default=2, help="Sampled continuations per held-out window")
    parser.add_argument("--eval-every", type=int, default=0, help="Run held-out eval every N groups (0 = end only)")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate --resume (or stock V32) without training")
    parser.add_argument("--eval-out", type=Path, help="Optional JSON path for --eval-only results")
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="With --eval-only: post-hoc gate ablation; otherwise: train & compare encoder variants",
    )
    parser.add_argument(
        "--ablate-variants",
        nargs="+",
        choices=list(ABLATION_VARIANTS),
        default=None,
        help="Variants to run in training --ablate mode",
    )
    return parser


def resolve_track_splits(dataset_path, *, train_tracks, eval_tracks, eval_start, eval_only):
    import pandas as pd
    total_tracks = pd.read_parquet(dataset_path / "metadata.parquet", columns=["BeatmapSetId"])["BeatmapSetId"].nunique()
    if not total_tracks:
        raise ValueError("Empty MMRS dataset")
    train_end = min(train_tracks, total_tracks)
    if eval_tracks == 0:
        return train_end, 0, 0
    if eval_start is None:
        start = 0 if eval_only else train_end
    else:
        start = eval_start
    if not eval_only and start < train_end:
        raise ValueError(
            f"Held-out --eval-start ({start}) overlaps training tracks [0, {train_end})"
        )
    if start >= total_tracks:
        raise ValueError(
            f"Dataset has {total_tracks} track(s); reduce --tracks or --eval-start so held-out tracks exist"
        )
    end = min(start + eval_tracks, total_tracks)
    return train_end, start, end


def main():
    parser = build_parser()
    opts = parser.parse_args()
    if opts.index_only and (
        not opts.lazer or opts.output or opts.precompute or opts.cached_only or opts.eval_only or opts.ablate
    ):
        parser.error("Use --index-only with --lazer and no adapter output, eval, ablation, or feature mode")
    if opts.lazer:
        from osuT5.dataset.lazer import index_lazer
        try:
            opts.dataset = index_lazer(opts.dataset, refresh=opts.index_only)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"Lazer metadata: {opts.dataset}")
        if opts.index_only:
            import pandas as pd
            cols = ["BeatmapSetId", "Ranked", "DifficultyRating"]
            full_cols = pd.read_parquet(opts.dataset / "metadata.parquet").columns
            for extra in ("PP", "RealmDifficultyRating"):
                if extra in full_cols:
                    cols.append(extra)
            maps = pd.read_parquet(opts.dataset / "metadata.parquet", columns=cols)
            rql = maps[maps["Ranked"].isin(DEFAULT_LAZER_RANKED_STATUSES)]
            print(
                f"{len(maps)} osu!standard map(s) across {maps.BeatmapSetId.nunique()} audio group(s) "
                f"({len(rql)} map(s) across {rql.BeatmapSetId.nunique()} group(s) ranked/approved/qualified/loved)"
            )
            if "PP" in rql.columns and len(rql):
                valid_pp = rql[rql["PP"] > 0]
                if len(valid_pp):
                    sr_drift = (
                        (valid_pp["DifficultyRating"] - valid_pp["RealmDifficultyRating"]).abs().mean()
                        if "RealmDifficultyRating" in valid_pp.columns
                        else 0.0
                    )
                    print(
                        f"rosu-pp (lazer) computed on {len(valid_pp)}/{len(rql)} R/Q/L map(s): "
                        f"SR median={valid_pp['DifficultyRating'].median():.2f}★, "
                        f"SS PP median={valid_pp['PP'].median():.1f}pp, "
                        f"mean |rosu - realm|={sr_drift:.3f}★"
                    )
            return

    training_ablation = opts.ablate and not opts.eval_only
    if opts.ablate_variants and not training_ablation:
        parser.error("--ablate-variants requires training --ablate (without --eval-only)")
    if opts.eval_out and not opts.eval_only:
        parser.error("--eval-out requires --eval-only")
    if opts.group < 2 or min(opts.tracks, opts.cycle_length, opts.tokens, opts.epochs, opts.eval_windows, opts.eval_samples, opts.sft_accum) < 1:
        parser.error("Use at least two candidates and positive counts")
    if opts.steps < 0 or (opts.steps == 0 and opts.sft_steps == 0 and not opts.eval_only):
        parser.error("Use positive --steps (or --steps 0 together with --sft-steps > 0)")
    if min(opts.save_every, opts.eval_tracks, opts.eval_every, opts.sft_steps, opts.sft_eval_every, opts.windows_per_map) < 0:
        parser.error("Counts must be non-negative")
    if opts.eval_start is not None and opts.eval_start < 0:
        parser.error("--eval-start must be non-negative")
    if opts.skip_groups is not None and opts.skip_groups < 0:
        parser.error("--skip-groups must be non-negative")
    if (
        not (0 < opts.lr < 1 and 0 < opts.proj_lr < 1 and 0 < opts.gate_lr < 1)
        or not (0 < opts.sft_lr < 1 and 0 < opts.sft_proj_lr < 1 and 0 < opts.sft_gate_lr < 1)
        or not 0 <= opts.beta < float("inf")
    ):
        parser.error("Invalid learning rate or KL penalty")

    if opts.eval_only:
        if opts.precompute or opts.rate or opts.output:
            parser.error("--eval-only cannot be combined with --precompute, --rate, or positional output")
        if opts.eval_tracks < 1:
            parser.error("--eval-only requires --eval-tracks >= 1")
    if training_ablation:
        if opts.aux or opts.decoder_only or opts.resume or opts.precompute or opts.rate:
            parser.error("Training --ablate manages variants automatically; omit --aux, --decoder-only, --resume, --precompute, and --rate")
        if opts.eval_tracks < 1:
            parser.error("Training --ablate requires --eval-tracks >= 1 to compare variants on held-out tracks")

    if opts.resume is not None:
        if not (opts.resume / "adapter_config.json").is_file():
            parser.error(f"Expected adapter_config.json inside --resume directory: {opts.resume}")
        if opts.precompute:
            parser.error("Cannot combine --resume with --precompute")

    resumed_aux = read_fusion_sources(opts.resume) if opts.resume is not None else None
    try:
        requested_names = aux_names(opts.aux)
    except ValueError as error:
        parser.error(str(error))
    if resumed_aux is not None:
        if requested_names:
            if not set(resumed_aux).issubset(set(requested_names)):
                parser.error(f"--aux {opts.aux} conflicts with checkpoint fusion encoders {resumed_aux}")
            names = list(resumed_aux) + [n for n in requested_names if n not in resumed_aux]
        else:
            names = list(resumed_aux)
    else:
        names = requested_names

    variants = list(opts.ablate_variants or ABLATION_VARIANTS) if training_ablation else []
    ablation_aux = [n for n in SOURCES if any(n in variant_spec(v)[0] for v in variants)]
    effective_aux = ablation_aux if training_ablation else names

    if opts.sft_steps > 0 and opts.steps == 0 and opts.sft_target == "fusion" and not effective_aux and not opts.diff_cond and not opts.eval_only:
        parser.error("--sft-target fusion with --steps 0 requires auxiliary encoders or --diff-cond")
    if training_ablation and opts.steps == 0 and opts.sft_target == "fusion" and "decoder_only" in variants:
        parser.error("decoder_only has no fusion layers for fusion-only SFT (--steps 0); omit decoder_only via --ablate-variants or use --sft-target all")
    if (opts.precompute or opts.cached_only) and not (opts.cache and effective_aux):
        parser.error("Cache modes require --cache and auxiliary encoders (--aux, resumed fusion, or --ablate)")
    if opts.precompute and opts.output:
        parser.error("Omit the adapter output directory for --precompute")
    if opts.cache and not effective_aux:
        parser.error("--cache requires auxiliary encoders (--aux, resumed fusion, or --ablate)")
    if opts.cache and opts.output and opts.cache.resolve().is_relative_to(opts.output.resolve()):
        parser.error("Keep the cache outside the output directory")
    if not opts.precompute and not opts.eval_only:
        if not opts.output:
            parser.error("Provide an output directory")
        in_place_resume = opts.resume is not None and opts.output.resolve() == opts.resume.resolve()
        if opts.output.exists() and not in_place_resume:
            parser.error("Output directory already exists (pass --resume with the same path to continue in-place)")
    if not (opts.dataset / "metadata.parquet").is_file():
        parser.error("Expected metadata.parquet in the MMRS dataset directory")
    if opts.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device available")

    try:
        train_end, eval_start, eval_end = resolve_track_splits(
            opts.dataset,
            train_tracks=opts.tracks,
            eval_tracks=opts.eval_tracks,
            eval_start=opts.eval_start,
            eval_only=opts.eval_only,
        )
    except ValueError as error:
        parser.error(str(error))

    args = config(
        opts.dataset,
        train_end,
        opts.device,
        eval_start=eval_start,
        eval_end=eval_end,
        seed=opts.seed,
        cycle_length=opts.cycle_length,
    )
    if opts.dt_augment is not None:
        args.data.dt_augment_prob = float(opts.dt_augment)
    elif opts.lazer:
        # Keep 1.0x speed by default so auxiliary feature caches stay warm; pass --dt-augment to enable.
        args.data.dt_augment_prob = 0
    try:
        ranked_statuses = resolve_ranked_statuses(opts.ranked_statuses, is_lazer=opts.lazer)
    except ValueError as error:
        parser.error(str(error))
    if opts.lazer or opts.ranked_statuses is not None:
        args.data.ranked_statuses = ranked_statuses
    if args.data.ranked_statuses is not None:
        import pandas as pd
        meta = pd.read_parquet(opts.dataset / "metadata.parquet", columns=["BeatmapSetId", "Ranked"])
        kept = meta[meta["Ranked"].isin(args.data.ranked_statuses)]
        print(
            f"Ranked status filter {args.data.ranked_statuses}: "
            f"{len(kept)}/{len(meta)} map(s) across {kept.BeatmapSetId.nunique()}/{meta.BeatmapSetId.nunique()} track(s)",
            flush=True,
        )
    setup_args(args)
    if opts.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    features = Features(effective_aux, opts.cache, require_cached=opts.cached_only)
    model_loader, tokenizer_loader = load_model_loaders(
        args.pretrained_path,
        args,
        device=torch.device(opts.device),
        attn_implementation="sdpa",
        gamemode=0,
    )
    tokenizer = tokenizer_loader()

    if opts.precompute:
        setup_args(args)
        dataset = get_dataset(args, test=False, parser=OsuParser(args, tokenizer), tokenizer=tokenizer)
        dataset.end = min(dataset.end, dataset.metadata.index.get_level_values(0).nunique())
        groups = 0
        for batch in DataLoader(dataset, batch_size=1):
            window = map_window(batch, tokenizer, opts.tokens)
            if window is None:
                continue
            _, conditions, target = window
            reference, _ = hits(target, tokenizer, args.data)
            if len(reference) < 2:
                continue
            features(conditions["frames"].to(opts.device))
            groups += 1
            print(f"Cached window {groups}", flush=True)
            if groups >= opts.steps:
                break
        if eval_end > eval_start:
            eval_dataset = get_dataset(args, test=True, parser=OsuParser(args, tokenizer), tokenizer=tokenizer)
            collect_eval_windows(
                eval_dataset,
                tokenizer,
                args,
                max_windows=opts.eval_windows,
                tokens=opts.tokens,
                device=opts.device,
                features=features,
                precompute=True,
            )
        if not groups:
            raise SystemExit("No usable map windows found")
        return

    base = model_loader()

    diff_params_predictor = None
    if opts.train_diff_params and not opts.eval_only and not opts.precompute:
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
    elif opts.resume is not None and not opts.eval_only and not opts.precompute:
        diff_params_predictor = load_diff_params_predictor(opts.resume, device="cpu")

    eval_windows = None
    rest_probe_items = None
    if eval_end > eval_start:
        eval_dataset = get_dataset(args, test=True, parser=OsuParser(args, tokenizer), tokenizer=tokenizer)
        use_dc_for_eval = opts.diff_cond or (opts.resume is not None and has_diff_cond(opts.resume))
        freeze_encoder_for_eval = bool(effective_aux) or opts.decoder_only or training_ablation or use_dc_for_eval
        eval_windows = collect_eval_windows(
            eval_dataset,
            tokenizer,
            args,
            max_windows=opts.eval_windows,
            tokens=opts.tokens,
            device=opts.device,
            base_encoder=base.get_encoder() if freeze_encoder_for_eval else None,
            features=features if effective_aux else None,
        )
        if not eval_windows:
            raise SystemExit("No usable held-out eval windows found")
        print(
            f"Prepared {len(eval_windows)} held-out window(s) from tracks [{eval_start}, {eval_end})",
            flush=True,
        )
        if opts.eval_rest_windows > 0 and not opts.eval_only:
            rest_probe_items = collect_rest_probe(eval_dataset, tokenizer, args, max_each=opts.eval_rest_windows)
            n_rest = sum(1 for *_, r in rest_probe_items if r)
            print(
                f"Prepared rest probe: {n_rest} rest + {len(rest_probe_items) - n_rest} mapped held-out window(s)",
                flush=True,
            )

    if opts.eval_only:
        if opts.resume is not None:
            model, names, _ = load_or_init_model(
                base,
                args,
                names=names,
                decoder_only=opts.decoder_only,
                device=opts.device,
                resume=opts.resume,
            )
            if opts.ablate:
                results = evaluate_ablation(
                    model,
                    eval_windows,
                    tokenizer,
                    args.data,
                    samples_per_window=opts.eval_samples,
                    seed=args.seed,
                )
            else:
                ref_cache = []
                base_res = evaluate_windows(
                    model,
                    eval_windows,
                    tokenizer,
                    args.data,
                    samples_per_window=opts.eval_samples,
                    seed=args.seed,
                    disable_adapter=True,
                    collect_ref_log_probs=ref_cache,
                )
                policy_res = evaluate_windows(
                    model,
                    eval_windows,
                    tokenizer,
                    args.data,
                    samples_per_window=opts.eval_samples,
                    seed=args.seed,
                    disable_adapter=False,
                    ref_log_probs=ref_cache,
                )
                base_res["reward_delta"] = 0.0
                base_res["nll_delta"] = 0.0
                policy_res["reward_delta"] = policy_res["reward"] - base_res["reward"]
                policy_res["nll_delta"] = policy_res["nll"] - base_res["nll"]
                results = {"base": base_res, "policy": policy_res}
        else:
            base_res = evaluate_windows(
                base,
                eval_windows,
                tokenizer,
                args.data,
                samples_per_window=opts.eval_samples,
                seed=args.seed,
                disable_adapter=True,
            )
            base_res["reward_delta"] = 0.0
            base_res["nll_delta"] = 0.0
            results = {"base": base_res}
        print(f"\nHeld-out evaluation:\n{format_eval_table(results)}", flush=True)
        if opts.eval_out:
            write_json_atomic(opts.eval_out, results)
            print(f"Saved evaluation results to {opts.eval_out}", flush=True)
        return

    if training_ablation:
        opts.output.mkdir(parents=True, exist_ok=True)
        summary = {}
        posthoc = {}
        for variant in variants:
            v_names, v_decoder_only = variant_spec(variant)
            print(f"\n=== Ablation variant: {variant} (aux={v_names or 'none'}) ===", flush=True)
            v_features = Features(v_names, opts.cache, require_cached=opts.cached_only)
            v_features.providers = {k: v for k, v in features.providers.items() if k in v_names}
            v_eval_windows = filter_eval_windows(eval_windows, v_names)
            model, v_eval = run_training(
                base=base,
                tokenizer=tokenizer,
                args=args,
                opts=opts,
                names=v_names,
                decoder_only=v_decoder_only,
                output=opts.output / variant,
                features=v_features,
                eval_windows=v_eval_windows,
                ablate_eval=(len(v_names) > 1),
            )
            features.providers.update(v_features.providers)
            if v_eval is not None:
                if "base" not in summary:
                    summary["base"] = v_eval["base"]
                key = "full" if "full" in v_eval else "policy"
                summary[variant] = v_eval[key]
                if len(v_names) > 1:
                    posthoc[variant] = v_eval
            base = unwrap_base_model(model)
        print(f"\n=== Ablation comparison ===\n{format_eval_table(summary)}", flush=True)
        write_json_atomic(opts.output / "ablation_summary.json", {"variants": summary, "posthoc": posthoc})
        print(f"Saved ablation summary to {opts.output / 'ablation_summary.json'}", flush=True)
        return

    run_training(
        base=base,
        tokenizer=tokenizer,
        args=args,
        opts=opts,
        names=names,
        decoder_only=opts.decoder_only,
        output=opts.output,
        features=features,
        eval_windows=eval_windows,
        resume=opts.resume,
        ablate_eval=bool(names) or opts.diff_cond or (opts.resume is not None and has_diff_cond(opts.resume)),
        use_diff_cond=opts.diff_cond,
        diff_params_predictor=diff_params_predictor,
        rest_probe_items=rest_probe_items,
    )


if __name__ == "__main__":
    main()
