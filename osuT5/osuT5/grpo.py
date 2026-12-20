"""Group-relative policy updates for V32 osu!standard MAP continuations."""
from dataclasses import dataclass
from math import dist
from statistics import mean

import torch
from transformers.modeling_outputs import BaseModelOutput

from .event import ContextType, EventType as E


@dataclass(frozen=True)
class Hit:
    ms: int
    x: int
    y: int
    kind: str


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


def reward(notes, errors, target):
    """Bounded proxies, relative to the same human-authored token window."""
    if not notes or not target:
        return -1.0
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
    return .45 * timing + .2 * density + .2 * flow + .15 * variety - min(1, errors / len(notes))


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


def forward(model, ids, conditions, pad):
    if "aux_features" in conditions:
        fused = model.audio_fusion(conditions["encoder_outputs"].last_hidden_state,
                                   conditions["aux_features"])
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
        return False
    old = []
    reference = {k: v for k, v in conditions.items() if k != "aux_features"}
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for i, actions in enumerate(group):
            with torch.no_grad(), model.disable_adapter():
                ref = log_probs(model, prefix, reference, actions, pad)
            policy = log_probs(model, prefix, conditions, actions, pad)
            selected = policy.gather(1, actions[:, None]).squeeze(1)
            if not epoch:
                old.append(selected.detach())
            ratio = (selected - old[i]).exp()
            objective = torch.minimum(ratio * advantages[i], ratio.clamp(.8, 1.2) * advantages[i])
            kl = (policy.exp() * (policy - ref)).sum(-1)
            ((beta * kl - objective).mean() / len(group)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return True
