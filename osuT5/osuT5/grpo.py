"""Group-relative policy updates for V32 osu!standard MAP continuations."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from math import cos, dist, pi, sqrt
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput

from .event import ContextType, EventType as E
from .rosu_metrics import compute_window_metrics, sr_pp_reward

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


@dataclass
class SftMetrics:
    loss: float = 0.0
    grad_norm: float = 0.0
    lora_grad_norm: float = 0.0
    proj_grad_norm: float = 0.0
    gate_grad_norm: float = 0.0
    tokens: int = 0
    gates: dict[str, float] = field(default_factory=dict)
    proj_norms: dict[str, float] = field(default_factory=dict)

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


def reward_breakdown(
    notes,
    errors,
    target,
    *,
    diff_params=None,
    target_sr=None,
    ref_metrics=None,
    use_rosu=True,
):
    """Bounded proxies + exact rosu_pp_py SR/PP/strain calibration relative to the reference window."""
    if not notes or not target:
        return {
            "total": -1.0,
            "timing": 0.0,
            "density": 0.0,
            "flow": 0.0,
            "variety": 0.0,
            "sr": 0.0,
            "pp": 0.0,
            "sr_err": 0.0,
            "sr_abs_err": 0.0,
            "pp_err": 0.0,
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

    sr_score = 0.0
    pp_score = 0.0
    sr_err = 0.0
    sr_abs_err = 0.0
    pp_err = 0.0
    rosu_active = False
    if use_rosu and len(notes) >= 2 and len(target) >= 2:
        ref_m = ref_metrics if ref_metrics is not None else compute_window_metrics(target, diff_params=diff_params)
        cand_m = compute_window_metrics(notes, diff_params=diff_params) if ref_m is not None else None
        if ref_m is not None and cand_m is not None:
            rosu_scores = sr_pp_reward(cand_m, ref_m, target_sr=target_sr)
            sr_score = rosu_scores["sr_score"]
            pp_score = rosu_scores["pp_score"]
            sr_err = rosu_scores["sr_err"]
            sr_abs_err = rosu_scores["sr_abs_err"]
            pp_err = rosu_scores["pp_err"]
            rosu_active = True

    if rosu_active:
        total = (
            .30 * timing
            + .15 * density
            + .15 * flow
            + .10 * variety
            + .18 * sr_score
            + .12 * pp_score
            - penalty
        )
    else:
        total = .45 * timing + .2 * density + .2 * flow + .15 * variety - penalty
    return {
        "total": total,
        "timing": timing,
        "density": density,
        "flow": flow,
        "variety": variety,
        "sr": sr_score,
        "pp": pp_score,
        "sr_err": sr_err,
        "sr_abs_err": sr_abs_err,
        "pp_err": pp_err,
        "penalty": penalty,
        "valid": 1.0,
    }


def reward(notes, errors, target, **kwargs):
    """Bounded proxies + exact rosu_pp_py SR/PP calibration relative to the same window."""
    return reward_breakdown(notes, errors, target, **kwargs)["total"]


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
                  if k in ("frames", "beatmap_idx", "difficulty", "mapper_idx", "song_position", "diff_params")}
    return prefix, conditions, target


def sft_window(batch):
    """Trim decoder inputs and labels to the last supervised target token in the window."""
    labels = batch["labels"]
    valid = labels[0].ne(-100).nonzero(as_tuple=False)
    if valid.numel() < 2:
        return None
    end = int(valid[-1].item()) + 1
    decoder_input_ids = batch["decoder_input_ids"][:, :end]
    trimmed_labels = labels[:, :end]
    conditions = {k: v for k, v in batch.items()
                  if k in ("frames", "beatmap_idx", "difficulty", "mapper_idx", "song_position", "diff_params")}
    return decoder_input_ids, trimmed_labels, conditions


def is_rest_window(batch, tokenizer, data):
    """True for windows whose human map part has fewer than 2 hit objects (break, intro, outro)."""
    labels = batch["labels"][0].tolist()
    if tokenizer.context_sos[ContextType.MAP] not in labels:
        return False
    window = map_window(batch, tokenizer, len(labels))
    return window is None or len(hits(window[2], tokenizer, data)[0]) < 2


@torch.no_grad()
def rest_probe(model, items, tokenizer, *, disable_adapter=False):
    """Teacher-forced probability that the map part is left empty (MAP eos right after MAP sos).

    ``items`` are (decoder_input_ids, conditions, is_rest). Reports the mean on held-out rest
    windows (``rest_p``, should be high) and on normally mapped windows (``false_rest_p``,
    should stay near zero). ``disable_adapter`` scores the stock model without adapters,
    auxiliary features or difficulty conditioning.
    """
    map_sos = tokenizer.context_sos[ContextType.MAP]
    map_eos = tokenizer.context_eos[ContextType.MAP]
    adapter_ctx = model.disable_adapter if disable_adapter and hasattr(model, "disable_adapter") else nullcontext
    rest, normal = [], []
    was_training = model.training
    model.eval()
    try:
        for ids, conditions, rest_window in items:
            positions = (ids[0] == map_sos).nonzero(as_tuple=False)
            if positions.numel() == 0:
                continue
            end = int(positions[0].item()) + 1
            cond = conditions
            if disable_adapter:
                cond = {k: v for k, v in conditions.items() if k not in ("aux_features", "diff_params")}
            with adapter_ctx():
                logits = forward(model, ids[:, :end], cond, tokenizer.pad_id).logits
            prob = torch.softmax(logits[0, -1].float(), dim=-1)[map_eos].item()
            (rest if rest_window else normal).append(prob)
    finally:
        model.train(was_training)
    return {
        "rest_p": mean(rest) if rest else None,
        "false_rest_p": mean(normal) if normal else None,
        "rest_windows": len(rest),
        "normal_windows": len(normal),
    }


def parameter_groups(model):
    """Partition trainable parameters into LoRA, fusion/cond projections, and scalar gates."""
    proj_params = []
    gate_params = []
    fusion = getattr(model, "audio_fusion", None)
    if fusion is not None:
        proj_params.extend(p for p in fusion.projections.parameters() if p.requires_grad)
        gate_params.extend(p for p in fusion.gates.parameters() if p.requires_grad)
    diff_cond = getattr(model, "diff_cond", None)
    if diff_cond is not None:
        proj_params.extend(p for p in diff_cond.net.parameters() if p.requires_grad)
        proj_params.extend(p for p in diff_cond.norm.parameters() if p.requires_grad)
        if diff_cond.gate.requires_grad:
            gate_params.append(diff_cond.gate)
    extra_ids = {id(p) for p in proj_params} | {id(p) for p in gate_params}
    lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in extra_ids]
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


def _clip_param_groups(lora_params, proj_params, gate_params, max_norm=1.0):
    """Clip LoRA, fusion projections, and scalar gates independently so gates cannot throttle matrices."""
    lora_grad = float(
        torch.nn.utils.clip_grad_norm_(lora_params, max_norm, error_if_nonfinite=True)
    ) if lora_params else 0.0
    proj_grad = float(
        torch.nn.utils.clip_grad_norm_(proj_params, max_norm, error_if_nonfinite=True)
    ) if proj_params else 0.0
    gate_grad = float(
        torch.nn.utils.clip_grad_norm_(gate_params, max_norm, error_if_nonfinite=True)
    ) if gate_params else 0.0
    total_grad = sqrt(lora_grad ** 2 + proj_grad ** 2 + gate_grad ** 2)
    return total_grad, lora_grad, proj_grad, gate_grad


def build_sft_optimizers(
    model,
    *,
    target="fusion",
    optim="adamw",
    lr=5e-5,
    proj_lr=3e-4,
    gate_lr=1e-3,
    weight_decay=0.01,
):
    """Build optimizer(s) for supervised warm-up (AdamW or Muon for 2D matrices + AdamW for scalars)."""
    if target not in ("fusion", "all"):
        raise ValueError(f"Unsupported SFT target: {target}")
    if optim not in ("adamw", "muon"):
        raise ValueError(f"Unsupported SFT optimizer: {optim}")

    lora_params, proj_params, gate_params = parameter_groups(model)
    selected_lora = lora_params if target == "all" else []
    selected_proj = proj_params
    selected_gate = gate_params

    if optim == "adamw":
        groups = []
        if selected_lora:
            groups.append({"name": "lora", "params": selected_lora, "lr": lr, "weight_decay": weight_decay})
        if selected_proj:
            groups.append({"name": "fusion_proj", "params": selected_proj, "lr": proj_lr, "weight_decay": weight_decay})
        if selected_gate:
            groups.append({"name": "fusion_gate", "params": selected_gate, "lr": gate_lr, "weight_decay": 0.0})
        if not groups:
            raise ValueError("No trainable parameters selected for SFT warm-up")
        optimizers = [torch.optim.AdamW(groups)]
    else:
        muon_groups = []
        adam_groups = []
        for name, params, group_lr, wd in (
            ("lora", selected_lora, lr, weight_decay),
            ("fusion_proj", selected_proj, proj_lr, weight_decay),
            ("fusion_gate", selected_gate, gate_lr, 0.0),
        ):
            matrix_params = [p for p in params if p.ndim == 2]
            other_params = [p for p in params if p.ndim != 2]
            if matrix_params:
                muon_groups.append({"name": name, "params": matrix_params, "lr": group_lr, "weight_decay": wd})
            if other_params:
                adam_groups.append({"name": name, "params": other_params, "lr": group_lr, "weight_decay": 0.0})
        optimizers = []
        if muon_groups:
            optimizers.append(torch.optim.Muon(muon_groups, adjust_lr_fn="match_rms_adamw"))
        if adam_groups:
            optimizers.append(torch.optim.AdamW(adam_groups))
        if not optimizers:
            raise ValueError("No trainable parameters selected for SFT warm-up")

    base_lrs = [[group["lr"] for group in opt.param_groups] for opt in optimizers]
    return optimizers, base_lrs


def set_cosine_lrs(optimizers, base_lrs, step, total_steps, *, min_ratio=0.1):
    """Apply cosine decay across SFT steps."""
    if total_steps <= 1:
        scale = 1.0
    else:
        progress = min(1.0, max(0.0, step / (total_steps - 1)))
        scale = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + cos(pi * progress))
    for opt, lrs in zip(optimizers, base_lrs):
        for group, base_lr in zip(opt.param_groups, lrs):
            group["lr"] = base_lr * scale


def sft_step(model, optimizers, examples, pad, *, max_grad_norm=1.0):
    """Run one gradient-accumulated supervised teacher-forced step."""
    if not examples:
        raise ValueError("No SFT examples provided")
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    opt_param_ids = {id(p) for opt in optimizers for group in opt.param_groups for p in group["params"]}
    lora_params, proj_params, gate_params = parameter_groups(model)
    lora_params = [p for p in lora_params if id(p) in opt_param_ids]
    proj_params = [p for p in proj_params if id(p) in opt_param_ids]
    gate_params = [p for p in gate_params if id(p) in opt_param_ids]
    total_loss = 0.0
    total_tokens = 0
    for decoder_input_ids, labels, conditions in examples:
        logits = forward(model, decoder_input_ids, conditions, pad).logits
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
        )
        (loss / len(examples)).backward()
        total_loss += loss.item() / len(examples)
        total_tokens += int(labels.ne(-100).sum().item())
    total_grad, lora_grad, proj_grad, gate_grad = _clip_param_groups(
        lora_params, proj_params, gate_params, max_norm=max_grad_norm
    )
    for opt in optimizers:
        opt.step()
    gates, proj_norms = _fusion_snapshot(model)
    return SftMetrics(
        loss=total_loss,
        grad_norm=total_grad,
        lora_grad_norm=lora_grad,
        proj_grad_norm=proj_grad,
        gate_grad_norm=gate_grad,
        tokens=total_tokens,
        gates=gates,
        proj_norms=proj_norms,
    )


def _fusion_snapshot(model):
    gates = {}
    proj_norms = {}
    fusion = getattr(model, "audio_fusion", None)
    if fusion is not None:
        stats = fusion.stats()
        for name, values in stats.items():
            gates[name] = values["gate"]
            proj_norms[name] = values["proj_norm"]
    diff_cond = getattr(model, "diff_cond", None)
    if diff_cond is not None:
        dc_stats = diff_cond.stats()
        gates["diff_cond"] = dc_stats["gate"]
        proj_norms["diff_cond"] = dc_stats["proj_norm"]
    return gates, proj_norms


def _autocast_ctx(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def forward(model, ids, conditions, pad, *, use_cache=False, past_key_values=None, attention_mask=None):
    if "encoder_outputs" in conditions:
        hidden = conditions["encoder_outputs"].last_hidden_state
        modified = False
        if "aux_features" in conditions and hasattr(model, "audio_fusion"):
            active = conditions.get("active_aux")
            hidden = model.audio_fusion(hidden, conditions["aux_features"], active=active)
            modified = True
        if (
            conditions.get("active_diff_cond", True)
            and conditions.get("diff_params") is not None
            and hasattr(model, "diff_cond")
        ):
            hidden = model.diff_cond(hidden, conditions["diff_params"])
            modified = True
        model_cond = (
            {"encoder_outputs": BaseModelOutput(last_hidden_state=hidden)}
            if modified
            else {"encoder_outputs": conditions["encoder_outputs"]}
        )
    else:
        model_cond = {
            k: v for k, v in conditions.items()
            if k not in ("aux_features", "active_aux", "active_diff_cond", "target_sr")
        }
        if not conditions.get("active_diff_cond", True) or not hasattr(model, "diff_cond"):
            model_cond.pop("diff_params", None)
    mask = ids.ne(pad) if attention_mask is None else attention_mask
    kwargs = dict(
        decoder_input_ids=ids,
        decoder_attention_mask=mask,
        use_cache=use_cache,
    )
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    with _autocast_ctx(ids.device):
        return model(**model_cond, **kwargs)


class RefPolicySnapshot:
    """Lightweight CPU snapshot of trainable adapter/fusion weights for SFT-anchored GRPO KL."""

    def __init__(self, model):
        lora_p, proj_p, gate_p = parameter_groups(model)
        params = lora_p + proj_p + gate_p
        self._entries = [(p, p.detach().cpu().clone()) for p in params]

    @contextmanager
    def active(self):
        saved = []
        with torch.no_grad():
            for param, ref_cpu in self._entries:
                saved.append(param.detach().clone())
                param.copy_(ref_cpu.to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for (param, _), cur in zip(self._entries, saved):
                    param.copy_(cur)


@torch.no_grad()
def sample(model, prefix, conditions, tokenizer, count, length, generator=None):
    # Cache audio encoding + decoder KV states for O(L) sampling instead of O(L^2).
    ids = prefix.expand(count, -1)
    done = torch.zeros(count, device=ids.device, dtype=torch.bool)
    lengths = torch.zeros_like(done, dtype=torch.long)
    past = None
    enc_cond = conditions
    for step in range(length):
        if step == 0:
            out = forward(model, prefix, enc_cond, tokenizer.pad_id, use_cache=False)
            hidden = out.encoder_last_hidden_state.expand(count, -1, -1)
            enc_cond = {"encoder_outputs": BaseModelOutput(last_hidden_state=hidden)}
            logits = out.logits[:, -1].float().expand(count, -1)
        elif past is None:
            out = forward(model, ids, enc_cond, tokenizer.pad_id, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1].float()
        else:
            out = forward(
                model,
                ids[:, -1:],
                enc_cond,
                tokenizer.pad_id,
                use_cache=True,
                past_key_values=past,
                attention_mask=ids.ne(tokenizer.pad_id),
            )
            past = out.past_key_values
            logits = out.logits[:, -1].float()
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


def update(model, optimizer, prefix, conditions, group, rewards, pad, beta, epochs, *, ref_snapshot=None):
    """Clipped GRPO with exact per-state KL to either a frozen SFT snapshot or stock V32."""
    scores = torch.tensor(rewards, device=prefix.device, dtype=torch.float32)
    advantages = (scores - scores.mean()) / scores.std(unbiased=False).clamp_min(1e-6)
    if not advantages.any():
        gates, proj_norms = _fusion_snapshot(model)
        return UpdateMetrics(updated=False, gates=gates, proj_norms=proj_norms)
    old = []
    reference = {
        k: v for k, v in conditions.items()
        if k not in ("aux_features", "active_aux", "diff_params", "active_diff_cond", "target_sr")
    }
    # Compute reference log-probs once per group (frozen across GRPO epochs).
    if ref_snapshot is not None:
        with torch.no_grad(), ref_snapshot.active():
            ref_lps = [log_probs(model, prefix, conditions, actions, pad).detach() for actions in group]
    else:
        with torch.no_grad(), model.disable_adapter():
            ref_lps = [log_probs(model, prefix, reference, actions, pad).detach() for actions in group]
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
            ref = ref_lps[i]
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
        total_grad, lora_grad, proj_grad, gate_grad = _clip_param_groups(
            lora_params, proj_params, gate_params, max_norm=1.0
        )
        lora_grads.append(lora_grad)
        proj_grads.append(proj_grad)
        gate_grads.append(gate_grad)
        total_grads.append(total_grad)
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
    active_diff_cond=True,
    ref_log_probs=None,
    collect_ref_log_probs=None,
):
    """Evaluate teacher-forced NLL, KL, and sampled rewards on fixed held-out windows."""
    if not windows:
        raise ValueError("No evaluation windows provided")
    totals = {
        k: [] for k in (
            "total", "timing", "density", "flow", "variety",
            "sr", "pp", "sr_err", "sr_abs_err", "pp_err", "penalty", "valid",
        )
    }
    nlls = []
    kls = []
    rel_rms = {}
    adapter_ctx = model.disable_adapter if hasattr(model, "disable_adapter") else nullcontext
    fusion = getattr(model, "audio_fusion", None)
    diff_cond = getattr(model, "diff_cond", None)
    for idx, (prefix, conditions, target, reference) in enumerate(windows):
        device = prefix.device
        target_ids = torch.tensor(target, device=device, dtype=torch.long)
        base_cond = {
            k: v for k, v in conditions.items()
            if k not in ("aux_features", "active_aux", "diff_params", "active_diff_cond", "target_sr")
        }
        diff_params = conditions.get("diff_params")
        target_sr = conditions.get("target_sr")
        if target_sr is None and "difficulty" in conditions:
            target_sr = float(conditions["difficulty"].detach().cpu().reshape(-1)[0].item())
        ref_metrics = compute_window_metrics(reference, diff_params=diff_params)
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
            eval_cond["active_diff_cond"] = bool(active_diff_cond)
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
            if diff_cond is not None and active_diff_cond and "diff_params" in eval_cond and "encoder_outputs" in eval_cond:
                dc_stats = diff_cond.stats(
                    eval_cond["encoder_outputs"].last_hidden_state,
                    eval_cond["diff_params"],
                )
                rel_rms.setdefault("diff_cond", []).append(dc_stats["relative_rms"])
            gen = torch.Generator(device=device).manual_seed(seed + idx)
            draws = sample(model, prefix, eval_cond, tokenizer, samples_per_window, len(target), gen)
        nlls.append(-policy_lp.gather(1, target_ids[:, None]).mean().item())
        kls.append(kl)
        for actions in draws:
            notes, errors = hits(actions.tolist(), tokenizer, data_args)
            breakdown = reward_breakdown(
                notes,
                errors,
                reference,
                diff_params=diff_params,
                target_sr=target_sr,
                ref_metrics=ref_metrics,
            )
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
        "sr": mean(totals["sr"]),
        "pp": mean(totals["pp"]),
        "sr_err": mean(totals["sr_err"]),
        "sr_abs_err": mean(totals["sr_abs_err"]),
        "pp_err": mean(totals["pp_err"]),
        "penalty": mean(totals["penalty"]),
        "valid_rate": mean(totals["valid"]),
        "nll": mean(nlls),
        "kl": mean(kls),
        "relative_rms": {name: mean(vals) for name, vals in rel_rms.items()},
    }


@torch.no_grad()
def evaluate_ablation(model, windows, tokenizer, data_args, *, samples_per_window=2, seed=0):
    """Evaluate stock V32 and post-hoc LoRA / auxiliary encoder / diff_cond ablations on held-out windows."""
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
    diff_cond = getattr(model, "diff_cond", None)
    if fusion is not None or diff_cond is not None:
        names = list(fusion.projections) if fusion is not None else []
        modes = [("lora_only", (), False)]
        if diff_cond is not None:
            modes.append(("lora+diff_cond", (), True))
        for name in names:
            modes.append((f"lora+{name}", (name,), False))
        if "parakeet" in names and "muscriptor" in names and len(names) > 2:
            modes.append(("lora+para+musc", ("parakeet", "muscriptor"), False))
        if "muscriptor" in names and "topline" in names and len(names) > 2:
            modes.append(("lora+musc+top", ("muscriptor", "topline"), False))
        if len(names) > 1 and diff_cond is not None:
            modes.append(("lora+aux", tuple(names), False))
        if (len(names) > 1) or (len(names) >= 1 and diff_cond is not None):
            modes.append(("full", tuple(names), diff_cond is not None))
        for label, active, use_dc in modes:
            results[label] = evaluate_windows(
                model,
                windows,
                tokenizer,
                data_args,
                samples_per_window=samples_per_window,
                seed=seed,
                disable_adapter=False,
                active_aux=active,
                active_diff_cond=use_dc,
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
        f"{'flow':>6} {'sr':>6} {'pp':>6} {'|dSR|':>6} {'valid':>6} {'nll':>7} {'d_nll':>8} {'kl':>8}"
    )
    lines = [header, "-" * len(header)]
    for label, entry in results.items():
        d_rew = entry.get("reward_delta", 0.0)
        d_nll = entry.get("nll_delta", 0.0)
        lines.append(
            f"{label:<20} {entry['reward']:>8.4f} {d_rew:>+8.4f} {entry['timing']:>7.4f} "
            f"{entry['density']:>6.4f} {entry['flow']:>6.4f} {entry.get('sr', 0.0):>6.4f} "
            f"{entry.get('pp', 0.0):>6.4f} {entry.get('sr_abs_err', 0.0):>6.3f} "
            f"{entry['valid_rate'] * 100:>5.1f}% {entry['nll']:>7.4f} {d_nll:>+8.4f} {entry['kl']:>8.5f}"
        )
    return "\n".join(lines)
