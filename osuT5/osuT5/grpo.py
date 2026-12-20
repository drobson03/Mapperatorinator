"""Group-relative policy updates for V32 osu!standard MAP continuations."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from math import dist, sqrt
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from transformers.modeling_outputs import BaseModelOutput

from .event import ContextType, EventType as E

STATE_FILENAME = "grpo_state.pt"
STATE_VERSION = 1


@dataclass(frozen=True)
class Hit:
    ms: int
    x: int
    y: int
    kind: str


@dataclass
class UpdateMetrics:
    updated: bool
    loss: float = 0.0
    kl: float = 0.0
    grad_norm: float = 0.0
    lora_grad_norm: float = 0.0
    proj_grad_norm: float = 0.0
    gate_grad_norm: float = 0.0
    clip_frac: float = 0.0
    gates: dict[str, float] = field(default_factory=dict)
    proj_norms: dict[str, float] = field(default_factory=dict)

    def __bool__(self):
        return self.updated

    def to_dict(self):
        return asdict(self)


def hits(ids, tokenizer, data):
    """Decode V32 types-last hit starts. Exclude slider control points and tails."""
    x0, x1, y0, _ = data.position_range
    p = data.position_precision
    width = (x1 - x0) // p + 1
    time = pos = None
    result = []
    errors = 0
    for token in ids:
        if token in (tokenizer.context_eos[ContextType.MAP], tokenizer.eos_id):
            break
        try:
            event = tokenizer.decode(token)
        except ValueError:
            errors += 1
            continue
        value = event.value
        if event.type == E.TIME_SHIFT:
            time, pos = value * 10, None
        elif event.type == E.POS:
            pos = (x0 + value % width * p, y0 + value // width * p)
        elif event.type == E.POS_REFINE and pos is not None:
            r = data.position_refinement
            n = p // r
            pos = (pos[0] + value % n * r, pos[1] + value // n * r)
        elif event.type in (E.CIRCLE, E.SLIDER_HEAD):
            if time is None or pos is None:
                errors += 1
            else:
                result.append(Hit(time, *pos, event.type.value))
            time = pos = None
    return result, errors


def movement(notes):
    return [dist((a.x, a.y), (b.x, b.y)) / max(1, b.ms - a.ms)
            for a, b in zip(notes, notes[1:])]


def reward_breakdown(notes, errors, target):
    """Bounded proxies, relative to the same human-authored token window."""
    if not notes or not target:
        return {
            "total": -1.0,
            "timing": 0.0,
            "density": 0.0,
            "flow": 0.0,
            "variety": 0.0,
            "penalty": 1.0,
            "valid": 0.0,
        }
    # One-to-one onset matching within two 10 ms ticks.
    i = matches = 0
    for note in notes:
        while i < len(target) and target[i].ms < note.ms - 20:
            i += 1
        if i < len(target) and abs(target[i].ms - note.ms) <= 20:
            matches += 1
            i += 1
    timing = 2 * matches / (len(notes) + len(target))
    density = min(len(notes), len(target)) / max(len(notes), len(target))
    speeds, expected = movement(notes), movement(target)
    flow = 1 / (1 + abs(mean(speeds or [0]) - mean(expected or [0])))
    patterns = lambda seq: {(a.kind, b.kind, round((b.ms - a.ms) / 20))
                            for a, b in zip(seq, seq[1:])}
    a, b = patterns(notes), patterns(target)
    variety = len(a & b) / max(1, len(a | b))
    errors += sum(not (0 <= h.x <= 512 and 0 <= h.y <= 384) for h in notes)
    errors += sum(b.ms <= a.ms for a, b in zip(notes, notes[1:]))
    penalty = min(1.0, errors / len(notes))
    total = .45 * timing + .2 * density + .2 * flow + .15 * variety - penalty
    return {
        "total": total,
        "timing": timing,
        "density": density,
        "flow": flow,
        "variety": variety,
        "penalty": penalty,
        "valid": 1.0,
    }


def reward(notes, errors, target):
    """Bounded proxies, relative to the same human-authored token window."""
    return reward_breakdown(notes, errors, target)["total"]


def map_window(batch, tokenizer, limit):
    """Labels at index i predict input i+1. Preserve the timing prefix and all conditioning."""
    labels = batch["labels"][0].tolist()
    start = tokenizer.context_sos[ContextType.MAP]
    end = tokenizer.context_eos[ContextType.MAP]
    if start not in labels:
        return None
    first = labels.index(start) + 1
    while first < len(labels) and labels[first] == -100:
        first += 1
    target = labels[first:first + limit]
    for stop in (end, -100, tokenizer.eos_id):
        if stop in target:
            target = target[:target.index(stop)]
    if not target:
        return None
    prefix = batch["decoder_input_ids"][:, :first + 1]
    conditions = {k: v for k, v in batch.items()
                  if k in ("frames", "beatmap_idx", "difficulty", "mapper_idx", "song_position")}
    return prefix, conditions, target


def parameter_groups(model):
    """Partition trainable parameters into LoRA, fusion projections, and fusion gates."""
    proj_params = []
    gate_params = []
    fusion_ids = set()
    fusion = getattr(model, "audio_fusion", None)
    if fusion is not None:
        proj_params = [p for p in fusion.projections.parameters() if p.requires_grad]
        gate_params = [p for p in fusion.gates.parameters() if p.requires_grad]
        fusion_ids = {id(p) for p in proj_params} | {id(p) for p in gate_params}
    lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in fusion_ids]
    return lora_params, proj_params, gate_params


def build_optimizer(model, lr=1e-5, proj_lr=1e-4, gate_lr=1e-3):
    """Create AdamW with separate learning rates for LoRA, fusion projections, and gates."""
    lora_params, proj_params, gate_params = parameter_groups(model)
    groups = []
    if lora_params:
        groups.append({"name": "lora", "params": lora_params, "lr": lr})
    if proj_params:
        groups.append({"name": "fusion_proj", "params": proj_params, "lr": proj_lr})
    if gate_params:
        groups.append({"name": "fusion_gate", "params": gate_params, "lr": gate_lr})
    if not groups:
        raise ValueError("Model has no trainable parameters")
    return torch.optim.AdamW(groups, weight_decay=0)


def set_optimizer_lrs(optimizer, lr=1e-5, proj_lr=1e-4, gate_lr=1e-3):
    """Re-apply component learning rates (e.g. after loading optimizer state on resume)."""
    targets = {"lora": lr, "fusion_proj": proj_lr, "fusion_gate": gate_lr}
    for group in optimizer.param_groups:
        name = group.get("name")
        if name in targets:
            group["lr"] = targets[name]


def _grad_norm(params):
    sq = 0.0
    for param in params:
        if param.grad is not None:
            sq += param.grad.detach().float().pow(2).sum().item()
    return sqrt(sq)


def _fusion_snapshot(model):
    fusion = getattr(model, "audio_fusion", None)
    if fusion is None:
        return {}, {}
    stats = fusion.stats()
    return (
        {name: values["gate"] for name, values in stats.items()},
        {name: values["proj_norm"] for name, values in stats.items()},
    )


def forward(model, ids, conditions, pad):
    if "aux_features" in conditions:
        active = conditions.get("active_aux")
        fused = model.audio_fusion(conditions["encoder_outputs"].last_hidden_state,
                                   conditions["aux_features"], active=active)
        conditions = {"encoder_outputs": BaseModelOutput(last_hidden_state=fused)}
    return model(**conditions, decoder_input_ids=ids, decoder_attention_mask=ids.ne(pad),
                 use_cache=False)


@torch.no_grad()
def sample(model, prefix, conditions, tokenizer, count, length, generator=None):
    # Cache the audio encoding for this group only. Recompute it with gradients for updates.
    ids = prefix.expand(count, -1)
    done = torch.zeros(count, device=ids.device, dtype=torch.bool)
    lengths = torch.zeros_like(done, dtype=torch.long)
    for step in range(length):
        out = forward(model, prefix if not step else ids, conditions, tokenizer.pad_id)
        if not step:
            hidden = out.encoder_last_hidden_state.expand(count, -1, -1)
            conditions = {"encoder_outputs": BaseModelOutput(last_hidden_state=hidden)}
        logits = out.logits[:, -1].float().expand(count, -1)
        token = torch.multinomial(logits.softmax(-1), 1, generator=generator)
        ids = torch.cat((ids, token), dim=1)
        lengths += ~done
        done |= token[:, 0].eq(tokenizer.eos_id) | token[:, 0].eq(tokenizer.context_eos[ContextType.MAP])
        if done.all():
            break
    return [row[prefix.size(1):prefix.size(1) + n] for row, n in zip(ids, lengths.tolist())]


def log_probs(model, prefix, conditions, actions, pad):
    ids = torch.cat((prefix, actions[None, :-1]), dim=1)
    logits = forward(model, ids, conditions, pad).logits[0, -len(actions):]
    return logits.float().log_softmax(-1)


def update(model, optimizer, prefix, conditions, group, rewards, pad, beta, epochs):
    """Clipped GRPO with exact per-state KL to the frozen, adapter-disabled base."""
    scores = torch.tensor(rewards, device=prefix.device, dtype=torch.float32)
    advantages = (scores - scores.mean()) / scores.std(unbiased=False).clamp_min(1e-6)
    if not advantages.any():
        gates, proj_norms = _fusion_snapshot(model)
        return UpdateMetrics(updated=False, gates=gates, proj_norms=proj_norms)
    old = []
    reference = {k: v for k, v in conditions.items() if k not in ("aux_features", "active_aux")}
    lora_params, proj_params, gate_params = parameter_groups(model)
    losses = []
    kls = []
    total_grads = []
    lora_grads = []
    proj_grads = []
    gate_grads = []
    clipped = 0
    tokens = 0
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        epoch_kl = 0.0
        for i, actions in enumerate(group):
            with torch.no_grad(), model.disable_adapter():
                ref = log_probs(model, prefix, reference, actions, pad)
            policy = log_probs(model, prefix, conditions, actions, pad)
            selected = policy.gather(1, actions[:, None]).squeeze(1)
            if not epoch:
                old.append(selected.detach())
            ratio = (selected - old[i]).exp()
            clipped += ((ratio < .8) | (ratio > 1.2)).sum().item()
            tokens += ratio.numel()
            objective = torch.minimum(ratio * advantages[i], ratio.clamp(.8, 1.2) * advantages[i])
            kl = (policy.exp() * (policy - ref)).sum(-1)
            loss = (beta * kl - objective).mean()
            (loss / len(group)).backward()
            epoch_loss += loss.item() / len(group)
            epoch_kl += kl.mean().item() / len(group)
        lora_grads.append(_grad_norm(lora_params))
        proj_grads.append(_grad_norm(proj_params))
        gate_grads.append(_grad_norm(gate_params))
        total_grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        total_grads.append(float(total_grad))
        optimizer.step()
        losses.append(epoch_loss)
        kls.append(epoch_kl)
    gates, proj_norms = _fusion_snapshot(model)
    return UpdateMetrics(
        updated=True,
        loss=mean(losses),
        kl=mean(kls),
        grad_norm=mean(total_grads),
        lora_grad_norm=mean(lora_grads),
        proj_grad_norm=mean(proj_grads),
        gate_grad_norm=mean(gate_grads),
        clip_frac=clipped / max(1, tokens),
        gates=gates,
        proj_norms=proj_norms,
    )


def save_training_state(directory, *, optimizer, groups, updates, seed, aux, generator=None):
    """Persist optimizer and GRPO progress atomically alongside the adapter."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": STATE_VERSION,
        "groups": int(groups),
        "updates": int(updates),
        "seed": seed,
        "aux": list(aux),
        "optimizer": optimizer.state_dict(),
        "generator_state": generator.get_state().cpu() if generator is not None else None,
    }
    with TemporaryDirectory(dir=directory) as tmp:
        temp = Path(tmp) / STATE_FILENAME
        torch.save(payload, temp)
        os.replace(temp, directory / STATE_FILENAME)


def load_training_state(directory):
    """Load saved GRPO progress if present; returns None for weight-only adapters."""
    path = Path(directory) / STATE_FILENAME
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("version") != STATE_VERSION:
        raise ValueError(f"Unsupported GRPO state version: {state.get('version')}")
    return state


@torch.no_grad()
def evaluate_windows(
    model,
    windows,
    tokenizer,
    data_args,
    *,
    samples_per_window=2,
    seed=0,
    disable_adapter=False,
    active_aux=None,
    ref_log_probs=None,
    collect_ref_log_probs=None,
):
    """Evaluate teacher-forced NLL, KL, and sampled rewards on fixed held-out windows."""
    if not windows:
        raise ValueError("No evaluation windows provided")
    totals = {k: [] for k in ("total", "timing", "density", "flow", "variety", "penalty", "valid")}
    nlls = []
    kls = []
    rel_rms = {}
    adapter_ctx = model.disable_adapter if hasattr(model, "disable_adapter") else nullcontext
    fusion = getattr(model, "audio_fusion", None)
    for idx, (prefix, conditions, target, reference) in enumerate(windows):
        device = prefix.device
        target_ids = torch.tensor(target, device=device, dtype=torch.long)
        base_cond = {k: v for k, v in conditions.items() if k not in ("aux_features", "active_aux")}
        if disable_adapter:
            eval_cond = base_cond
            with adapter_ctx():
                policy_lp = log_probs(model, prefix, eval_cond, target_ids, tokenizer.pad_id)
                if collect_ref_log_probs is not None:
                    collect_ref_log_probs.append(policy_lp.detach())
                gen = torch.Generator(device=device).manual_seed(seed + idx)
                draws = sample(model, prefix, eval_cond, tokenizer, samples_per_window, len(target), gen)
            kl = 0.0
        else:
            eval_cond = dict(conditions)
            if "aux_features" in eval_cond and active_aux is not None:
                eval_cond["active_aux"] = tuple(active_aux)
            policy_lp = log_probs(model, prefix, eval_cond, target_ids, tokenizer.pad_id)
            if ref_log_probs is not None:
                ref_lp = ref_log_probs[idx]
            else:
                with adapter_ctx():
                    ref_lp = log_probs(model, prefix, base_cond, target_ids, tokenizer.pad_id)
            kl = (policy_lp.exp() * (policy_lp - ref_lp)).sum(-1).mean().item()
            if fusion is not None and "aux_features" in eval_cond and "encoder_outputs" in eval_cond:
                active_names = list(fusion.projections) if active_aux is None else list(active_aux)
                if active_names:
                    stats = fusion.stats(
                        eval_cond["encoder_outputs"].last_hidden_state,
                        eval_cond["aux_features"],
                        active=active_names,
                    )
                    for name, values in stats.items():
                        rel_rms.setdefault(name, []).append(values["relative_rms"])
            gen = torch.Generator(device=device).manual_seed(seed + idx)
            draws = sample(model, prefix, eval_cond, tokenizer, samples_per_window, len(target), gen)
        nlls.append(-policy_lp.gather(1, target_ids[:, None]).mean().item())
        kls.append(kl)
        for actions in draws:
            notes, errors = hits(actions.tolist(), tokenizer, data_args)
            breakdown = reward_breakdown(notes, errors, reference)
            for key, value in breakdown.items():
                totals[key].append(value)
    return {
        "windows": len(windows),
        "samples": len(totals["total"]),
        "reward": mean(totals["total"]),
        "timing": mean(totals["timing"]),
        "density": mean(totals["density"]),
        "flow": mean(totals["flow"]),
        "variety": mean(totals["variety"]),
        "penalty": mean(totals["penalty"]),
        "valid_rate": mean(totals["valid"]),
        "nll": mean(nlls),
        "kl": mean(kls),
        "relative_rms": {name: mean(vals) for name, vals in rel_rms.items()},
    }


@torch.no_grad()
def evaluate_ablation(model, windows, tokenizer, data_args, *, samples_per_window=2, seed=0):
    """Evaluate stock V32 and post-hoc LoRA / auxiliary encoder ablations on held-out windows."""
    ref_cache = []
    results = {
        "base": evaluate_windows(
            model,
            windows,
            tokenizer,
            data_args,
            samples_per_window=samples_per_window,
            seed=seed,
            disable_adapter=True,
            collect_ref_log_probs=ref_cache,
        )
    }
    fusion = getattr(model, "audio_fusion", None)
    if fusion is not None:
        names = list(fusion.projections)
        modes = [("lora_only", ())]
        for name in names:
            modes.append((f"lora+{name}", (name,)))
        if len(names) > 1:
            modes.append(("full", tuple(names)))
        for label, active in modes:
            results[label] = evaluate_windows(
                model,
                windows,
                tokenizer,
                data_args,
                samples_per_window=samples_per_window,
                seed=seed,
                disable_adapter=False,
                active_aux=active,
                ref_log_probs=ref_cache,
            )
    elif hasattr(model, "disable_adapter"):
        results["policy"] = evaluate_windows(
            model,
            windows,
            tokenizer,
            data_args,
            samples_per_window=samples_per_window,
            seed=seed,
            disable_adapter=False,
            ref_log_probs=ref_cache,
        )
    base_reward = results["base"]["reward"]
    base_nll = results["base"]["nll"]
    for label, entry in results.items():
        entry["reward_delta"] = 0.0 if label == "base" else entry["reward"] - base_reward
        entry["nll_delta"] = 0.0 if label == "base" else entry["nll"] - base_nll
    return results


def format_eval_table(results):
    """Render evaluation / ablation metrics as a compact fixed-width table."""
    header = (
        f"{'mode':<20} {'reward':>8} {'d_rew':>8} {'timing':>7} {'dens':>6} "
        f"{'flow':>6} {'var':>6} {'valid':>6} {'nll':>7} {'d_nll':>8} {'kl':>8}"
    )
    lines = [header, "-" * len(header)]
    for label, entry in results.items():
        d_rew = entry.get("reward_delta", 0.0)
        d_nll = entry.get("nll_delta", 0.0)
        lines.append(
            f"{label:<20} {entry['reward']:>8.4f} {d_rew:>+8.4f} {entry['timing']:>7.4f} "
            f"{entry['density']:>6.4f} {entry['flow']:>6.4f} {entry['variety']:>6.4f} "
            f"{entry['valid_rate'] * 100:>5.1f}% {entry['nll']:>7.4f} {d_nll:>+8.4f} {entry['kl']:>8.5f}"
        )
    return "\n".join(lines)
