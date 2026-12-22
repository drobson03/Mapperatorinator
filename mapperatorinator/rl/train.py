"""GRPO fine-tuning loop with optional supervised (SFT) warm-up, periodic held-out eval and checkpointing."""

from copy import deepcopy
from statistics import mean, pstdev

import torch
from torch.utils.data import DataLoader

from mapperatorinator.conditioning.auxiliary import SONG_SOURCES
from mapperatorinator.event import EventType

from mapperatorinator.rl.checkpoint import (
    append_metrics,
    load_or_init_model,
    restore_optimizer,
    save_adapter,
    save_checkpoint,
)
from mapperatorinator.rl.data import build_dataset, iter_windows, prefetch_batches
from mapperatorinator.rl.grpo import (
    REF_ANCHOR_FILENAME,
    REWARD_KEYS,
    RefPolicySnapshot,
    build_optimizer,
    build_sft_optimizers,
    build_soft_target_spec,
    encode_conditions,
    evaluate_against_base,
    format_eval_table,
    hits,
    is_rest_window,
    is_truncated,
    map_window,
    parameter_groups,
    rest_probe,
    reward_breakdown,
    sample,
    set_cosine_lrs,
    sft_step,
    sft_window,
    target_sr_of,
    update,
)
from mapperatorinator.beatmap.metrics import compute_window_metrics
from mapperatorinator.training.setup import setup_args

def rate(notes):
    print("Candidate (time in ms, x, y, type):", [(h.ms, h.x, h.y, h.kind) for h in notes])
    while True:
        value = input("Preference [0-5]: ").strip()
        if value in ("0", "1", "2", "3", "4", "5"):
            return int(value) / 5

def format_grads(metrics, per_group=True):
    text = f"grad={metrics.grad_norm:.3f}"
    if per_group:
        text += (f" (lora={metrics.lora_grad_norm:.3f} proj={metrics.proj_grad_norm:.3f}"
                 f" gate={metrics.gate_grad_norm:.3f})")
    return text

def format_gates(metrics):
    if not metrics.gates:
        return []
    return ["gates={" + ", ".join(f"{k}: {v:.5f}" for k, v in metrics.gates.items()) + "}"]

def format_step_log(group, metrics, scores, has_fusion):
    reward_str = ", ".join(f"{s:.3f}" for s in scores)
    parts = [
        f"group={group}",
        f"updated={metrics.updated}",
        f"reward={mean(scores):.4f} [{reward_str}]",
    ]
    if metrics.updated:
        parts += [f"kl={metrics.kl:.5f}", format_grads(metrics, has_fusion), f"clip={metrics.clip_frac:.2f}"]
    return " ".join(parts + format_gates(metrics))

def format_sft_log(step, total_steps, metrics, has_fusion):
    parts = [
        f"sft={step}/{total_steps}",
        f"loss={metrics.loss:.4f}",
        f"tokens={metrics.tokens}",
        format_grads(metrics, has_fusion),
    ]
    return " ".join(parts + format_gates(metrics))

def format_rest_probe(probe):
    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"
    b, q = probe["base"], probe["policy"]
    return (
        f"Rest probe (P[empty map], {q['rest_windows']} rest / {q['normal_windows']} mapped held-out windows): "
        f"rest_p base={fmt(b['rest_p'])} policy={fmt(q['rest_p'])} | "
        f"false_rest_p base={fmt(b['false_rest_p'])} policy={fmt(q['false_rest_p'])}"
    )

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
    fusion_proj = (
        "temporal"
        if getattr(opts, "fusion_temporal", False)
        else ("mlp" if getattr(opts, "fusion_mlp", False) else "linear")
    )
    model, names, state = load_or_init_model(
        base,
        args,
        names=names,
        decoder_only=decoder_only,
        device=opts.device,
        resume=resume,
        use_diff_cond=use_diff_cond,
        fusion_proj=fusion_proj,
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

    windows_per_map = getattr(opts, "windows_per_map", 0)
    needs_audio_meta = any(n in SONG_SOURCES for n in names)
    dataset = build_dataset(args, tokenizer, windows_per_map=windows_per_map, audio_meta=needs_audio_meta)
    if not dataset.end:
        raise ValueError("Empty MMRS dataset")
    frozen_encoder = has_extra_cond or decoder_only
    aux_features = features if names else None

    def prepare_conditions(conditions):
        conditions = {
            k: (v.to(opts.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in conditions.items()
        }
        if frozen_encoder:
            conditions = encode_conditions(base.get_encoder(), conditions, aux_features)
        return conditions

    def usable_windows():
        batches = prefetch_batches(DataLoader(dataset, batch_size=1), maxsize=6)
        return iter_windows(batches, tokenizer, args.data, opts.tokens)

    pending_metrics = []
    checkpoint_written = output.exists()
    prepared_rest_items = None
    cached_base_rest = None
    eval_base_cache = {}

    def run_rest_probe():
        nonlocal prepared_rest_items, cached_base_rest
        if not rest_probe_items:
            return None
        if prepared_rest_items is None:
            prepared_rest_items = [
                (ids.to(opts.device), prepare_conditions(cond), rest_window)
                for ids, cond, rest_window in rest_probe_items
            ]
        if cached_base_rest is None:
            cached_base_rest = rest_probe(model, prepared_rest_items, tokenizer, disable_adapter=True)
        return {
            "base": cached_base_rest,
            "policy": rest_probe(model, prepared_rest_items, tokenizer),
        }

    sample_temperature = float(getattr(opts, "temperature", 0.9))
    sample_top_p = float(getattr(opts, "top_p", 0.9))

    def run_eval(step_label, *, phase="grpo", full_ablation=False):
        if not eval_windows:
            return None
        results = evaluate_against_base(
            model,
            eval_windows,
            tokenizer,
            args.data,
            samples_per_window=opts.eval_samples,
            seed=args.seed,
            ablate=full_ablation and ablate_eval and has_extra_cond,
            temperature=sample_temperature,
            top_p=sample_top_p,
            base_cache=eval_base_cache,
        )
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
    saved_sft_nll = state.get("best_sft_nll") if state else None
    saved_grpo_rew = state.get("best_grpo_reward") if state else None
    best_sft_nll = float(saved_sft_nll) if saved_sft_nll is not None else float("inf")
    best_grpo_reward = float(saved_grpo_rew) if saved_grpo_rew is not None else float("-inf")
    interrupted = False

    def _eval_policy_entry(eval_res):
        if not eval_res:
            return None, None
        key = "full" if "full" in eval_res else ("policy" if "policy" in eval_res else None)
        return key, (eval_res[key] if key is not None else None)

    def maybe_save_best_sft(eval_res, step_num):
        nonlocal best_sft_nll
        key, entry = _eval_policy_entry(eval_res)
        if entry is None:
            return
        nll = entry.get("nll")
        if nll is not None and nll < best_sft_nll:
            best_sft_nll = nll
            best_dir = output / "best_sft"
            save_adapter(best_dir, model, args, names=names, diff_params_predictor=diff_params_predictor)
            print(
                f"Saved best SFT checkpoint at sft={step_num} ({key} nll={nll:.4f}) to {best_dir}",
                flush=True,
            )

    def maybe_save_best_grpo(eval_res, group_num):
        nonlocal best_grpo_reward
        key, entry = _eval_policy_entry(eval_res)
        if entry is None:
            return
        rew = entry.get("reward")
        if rew is not None and rew > best_grpo_reward:
            best_grpo_reward = rew
            best_dir = output / "best_grpo"
            save_adapter(best_dir, model, args, names=names, diff_params_predictor=diff_params_predictor)
            print(
                f"Saved best GRPO checkpoint at group={group_num} ({key} reward={rew:.4f}) to {best_dir}",
                flush=True,
            )

    if opts.sft_steps > 0:
        if opts.sft_target == "fusion" and not has_extra_cond:
            print("Skipping fusion-only SFT warm-up (no auxiliary encoders or diff_cond active)", flush=True)
        else:
            sft_map_only = getattr(opts, "sft_map_only", True)
            sft_rhythm_weight = float(getattr(opts, "sft_rhythm_weight", 1.0))
            sft_lookback = getattr(opts, "sft_lookback", None)
            sft_timing_jitter = int(getattr(opts, "sft_timing_jitter", 0) or 0)
            sft_soft_targets = bool(getattr(opts, "sft_soft_targets", True))
            soft_target_spec = build_soft_target_spec(tokenizer, args.data) if sft_soft_targets else None
            rhythm_token_range = None
            if sft_rhythm_weight != 1.0 and EventType.TIME_SHIFT in getattr(tokenizer, "event_start", {}):
                rhythm_token_range = (
                    tokenizer.event_start[EventType.TIME_SHIFT],
                    tokenizer.event_end[EventType.TIME_SHIFT],
                )
            sft_args = deepcopy(args)
            if sft_lookback is not None:
                sft_args.data.lookback = float(sft_lookback)
            if sft_timing_jitter > 0:
                sft_args.data.timing_random_offset = sft_timing_jitter
            sft_dataset = build_dataset(
                sft_args, tokenizer, windows_per_map=windows_per_map, audio_meta=needs_audio_meta
            )
            print(
                f"Starting SFT warm-up: steps={opts.sft_steps}, accum={opts.sft_accum}, "
                f"target={opts.sft_target}, optim={opts.sft_optim}, map_only={sft_map_only}, "
                f"lookback={sft_args.data.lookback}, timing_jitter={sft_args.data.timing_random_offset}, "
                f"rhythm_weight={sft_rhythm_weight}, soft_targets={soft_target_spec is not None}",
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

                def run_sft_step():
                    nonlocal sft_completed
                    set_cosine_lrs(sft_optimizers, sft_base_lrs, sft_completed, opts.sft_steps)
                    sft_metrics = sft_step(
                        model,
                        sft_optimizers,
                        examples,
                        tokenizer.pad_id,
                        rhythm_weight=sft_rhythm_weight,
                        rhythm_token_range=rhythm_token_range,
                        soft_targets=soft_target_spec,
                    )
                    examples.clear()
                    sft_completed += 1
                    pending_metrics.append({"type": "sft", "step": sft_completed, **sft_metrics.to_dict()})
                    print(
                        format_sft_log(sft_completed, opts.sft_steps, sft_metrics, has_extra_cond)
                        + f" | rests={sft_rest_windows}/{sft_windows_seen}",
                        flush=True,
                    )

                while sft_completed < opts.sft_steps and not interrupted:
                    pass_usable = 0
                    for batch in prefetch_batches(DataLoader(sft_dataset, batch_size=1), maxsize=6):
                        # Rest windows (breaks, intros, outros) teach the model where to leave the map empty.
                        rest_window = is_rest_window(batch, tokenizer, args.data)
                        if rest_window and not getattr(opts, "sft_rests", True):
                            continue
                        if not rest_window and map_window(batch, tokenizer, opts.tokens) is None:
                            continue
                        sft_ex = sft_window(batch, tokenizer, map_only=sft_map_only)
                        if sft_ex is None:
                            continue
                        pass_usable += 1
                        sft_windows_seen += 1
                        sft_rest_windows += int(rest_window)
                        dec_in, labels, conditions = sft_ex
                        examples.append((
                            dec_in.to(opts.device, non_blocking=True),
                            labels.to(opts.device, non_blocking=True),
                            prepare_conditions(conditions),
                        ))
                        if len(examples) < opts.sft_accum:
                            continue
                        run_sft_step()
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
                    run_sft_step()
            except KeyboardInterrupt:
                interrupted = True
                print("\nInterrupted during SFT warm-up; saving latest progress if available...", flush=True)
            finally:
                for param in lora_params_to_restore:
                    param.requires_grad_(True)
            if not interrupted and eval_windows and sft_completed > 0:
                sft_eval = run_eval(sft_completed, phase="sft", full_ablation=(opts.steps == 0))
                maybe_save_best_sft(sft_eval, sft_completed)

    init_eval = sft_eval
    if not interrupted and eval_windows and opts.eval_every > 0 and opts.steps > 0 and init_eval is None:
        init_eval = run_eval(start_groups)
    # Protect best_grpo against saving a checkpoint worse than the pre-GRPO starting policy.
    _, init_entry = _eval_policy_entry(init_eval)
    if init_entry is not None and init_entry.get("reward") is not None:
        best_grpo_reward = max(best_grpo_reward, float(init_entry["reward"]))

    seen_usable = 0
    run_groups = 0
    run_updates = 0
    total_groups = start_groups
    total_updates = start_updates
    ref_snapshot = None

    if opts.steps > 0 and not interrupted:
        kl_anchor_mode = getattr(opts, "kl_anchor", "auto")
        use_sft_anchor = (
            kl_anchor_mode == "sft"
            or (kl_anchor_mode == "auto" and (sft_completed > 0 or resume is not None))
        )
        anchor_source = "base_v32"
        if use_sft_anchor:
            loaded_anchor = (
                RefPolicySnapshot.load(model, resume)
                if (resume is not None and sft_completed == 0)
                else None
            )
            if loaded_anchor is not None:
                ref_snapshot = loaded_anchor
                anchor_source = f"persisted_sft_anchor({resume / REF_ANCHOR_FILENAME})"
            else:
                ref_snapshot = RefPolicySnapshot(model)
                anchor_source = "sft_snapshot"
        print(
            f"Starting GRPO: steps={opts.steps}, beta={opts.beta}, "
            f"temp={sample_temperature}, top_p={sample_top_p}, kl_anchor={anchor_source}",
            flush=True,
        )
        # Reset deterministic window order for GRPO after any SFT warm-up passes.
        if sft_completed > 0:
            setup_args(args)
            dataset = build_dataset(args, tokenizer, windows_per_map=windows_per_map, audio_meta=needs_audio_meta)
        try:
            for _, prefix, conditions, target, reference in usable_windows():
                if seen_usable < skip_windows:
                    seen_usable += 1
                    continue
                seen_usable += 1
                prefix = prefix.to(opts.device, non_blocking=True)
                target_sr = target_sr_of(conditions)
                diff_params = conditions.get("diff_params")
                conditions = prepare_conditions(conditions)
                ref_metrics = compute_window_metrics(reference, diff_params=diff_params)
                group = sample(
                    model, prefix, conditions, tokenizer, opts.group, len(target), generator,
                    temperature=sample_temperature, top_p=sample_top_p,
                )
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
                        truncated=is_truncated(actions, tokenizer, len(target)),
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
                    **{("valid_rate" if key == "valid" else key): mean(b[key] for b in breakdowns)
                       for key in REWARD_KEYS if key != "total"},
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
                        best_grpo_reward=(best_grpo_reward if best_grpo_reward > float("-inf") else None),
                        best_sft_nll=(best_sft_nll if best_sft_nll < float("inf") else None),
                    )
                    if ref_snapshot is not None and not (output / REF_ANCHOR_FILENAME).is_file():
                        ref_snapshot.save(output)
                    checkpoint_written = True
                    print(f"Saved checkpoint at group={total_groups} to {output}", flush=True)
                if eval_windows and opts.eval_every > 0 and run_groups % opts.eval_every == 0 and run_groups < opts.steps:
                    mid_grpo_eval = run_eval(total_groups)
                    maybe_save_best_grpo(mid_grpo_eval, total_groups)
                if run_groups >= opts.steps:
                    break
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted; saving latest progress if available...", flush=True)

    final_eval = sft_eval
    if not interrupted and eval_windows and opts.steps > 0 and total_updates > 0:
        final_eval = run_eval(total_groups, full_ablation=True)
        maybe_save_best_grpo(final_eval, total_groups)

    if not total_updates and not sft_completed:
        raise SystemExit("No informative groups or SFT steps. Check the MMRS data or increase --tokens/--group.")

    save_checkpoint(
        output, model, optimizer, args,
        groups=total_groups, updates=total_updates, seed=args.seed,
        names=names, generator=generator, pending_metrics=pending_metrics,
        diff_params_predictor=diff_params_predictor,
        best_grpo_reward=(best_grpo_reward if best_grpo_reward > float("-inf") else None),
        best_sft_nll=(best_sft_nll if best_sft_nll < float("inf") else None),
    )
    if ref_snapshot is not None and not (output / REF_ANCHOR_FILENAME).is_file():
        ref_snapshot.save(output)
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
