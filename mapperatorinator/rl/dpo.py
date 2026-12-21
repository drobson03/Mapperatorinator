"""Preference optimization (DPO and SimPO) for V32 osu!standard RLHF."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from mapperatorinator.rl.grpo import OptimMetrics, clip_grads, conditioning_snapshot, log_probs, parameter_groups, sample


@dataclass
class DpoMetrics(OptimMetrics):
    accuracy: float = 0.0
    margin: float = 0.0
    chosen_reward: float = 0.0
    rejected_reward: float = 0.0
    kl_chosen: float = 0.0
    kl_rejected: float = 0.0
    nll_chosen: float = 0.0


def sample_candidates(model, prefix, conditions, tokenizer, count, length, *, temperature=1.0, top_p=0.95,
                      generator=None):
    """Sample diverse MAP continuations with temperature and nucleus (top-p) filtering."""
    return sample(model, prefix, conditions, tokenizer, count, length, generator,
                  temperature=temperature, top_p=top_p)


def sequence_logp(model, prefix, conditions, actions, pad):
    """Differentiable sum and mean log-probability of an action sequence under model."""
    lp = log_probs(model, prefix, conditions, actions, pad)
    selected = lp.gather(1, actions[:, None]).squeeze(1)
    return selected.sum(), selected.mean()


def segments_logp(model, segments, pad):
    """Sum and token-mean log-probability over several (prefix, conditions, actions) windows.

    Used for long A/B clips that span multiple model windows, where each map keeps its own
    decoder prefix (its own timing/history context) for every window.
    """
    total = None
    count = 0
    for seg in segments:
        seg_sum, _ = sequence_logp(model, seg["prefix"], seg["conditions"], seg["actions"], pad)
        total = seg_sum if total is None else total + seg_sum
        count += int(seg["actions"].numel())
    if total is None or count == 0:
        raise ValueError("segments_logp needs at least one non-empty segment")
    return total, total / count


def _pair_policy_logps(model, pair, pad):
    if "chosen_segments" in pair:
        sum_w, mean_w = segments_logp(model, pair["chosen_segments"], pad)
        sum_l, mean_l = segments_logp(model, pair["rejected_segments"], pad)
    else:
        sum_w, mean_w = sequence_logp(model, pair["prefix"], pair["conditions"], pair["chosen"], pad)
        sum_l, mean_l = sequence_logp(model, pair["prefix"], pair["conditions"], pair["rejected"], pad)
    return sum_w, mean_w, sum_l, mean_l


def _backward_segments(model, segments, pad, coef_sum):
    """Backpropagate coef_sum * sum_logp one window at a time (bounded activation memory)."""
    for seg in segments:
        seg_sum, _ = sequence_logp(model, seg["prefix"], seg["conditions"], seg["actions"], pad)
        (coef_sum * seg_sum).backward()


def dpo_loss(policy_w, policy_l, ref_w, ref_l, *, beta=0.1, label_smoothing=0.05):
    """Conservative DPO (cDPO) loss on sequence log-probabilities."""
    logratios = (policy_w - policy_l) - (ref_w - ref_l)
    logits = beta * logratios
    loss = -(1.0 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)
    chosen_reward = (beta * (policy_w - ref_w)).detach()
    rejected_reward = (beta * (policy_l - ref_l)).detach()
    margin = (chosen_reward - rejected_reward).detach()
    acc = (margin > 0).float()
    return loss, acc, margin, chosen_reward, rejected_reward


def simpo_loss(policy_w, policy_l, *, beta=2.0, gamma=0.3, label_smoothing=0.0):
    """Reference-free SimPO loss on mean per-token log-probabilities.

    logits = beta * (mean_logp_w - mean_logp_l) - gamma. Averaging over tokens removes the
    length bias of summed DPO, and the target margin gamma keeps pushing until the chosen
    map is preferred by at least gamma / beta nats per token.
    """
    gap = beta * (policy_w - policy_l)
    logits = gap - gamma
    loss = -(1.0 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)
    chosen_reward = (beta * policy_w).detach()
    rejected_reward = (beta * policy_l).detach()
    margin = gap.detach()
    acc = (margin > 0).float()
    return loss, acc, margin, chosen_reward, rejected_reward


def dpo_step(
    model,
    optimizer,
    pairs,
    pad,
    *,
    beta=0.1,
    label_smoothing=0.05,
    max_grad_norm=1.0,
    length_normalize=True,
    loss_type="dpo",
    gamma=0.3,
    nll_weight=0.0,
):
    """Run one gradient-accumulated DPO or SimPO step across a batch of preference pairs.

    Each element of `pairs` is a dict with keys:
      prefix, conditions, chosen, rejected, ref_chosen_logp, ref_rejected_logp
    or, for clips spanning several model windows, chosen_segments / rejected_segments
    (lists of {prefix, conditions, actions}) in place of prefix, conditions, chosen, rejected.
    When `length_normalize=True`, ref_*_logp must be mean per-token log-probs (recommended
    when chosen/rejected lengths differ so DPO does not reward shorter continuations).

    `loss_type="simpo"` ignores the reference log-probs in the loss (always length-normalized);
    when present they are only used to report drift. `nll_weight > 0` adds an RPO-style anchor
    `nll_weight * mean NLL(chosen)` so preference updates cannot drift into degenerate syntax.
    """
    if loss_type not in ("dpo", "simpo"):
        raise ValueError(f"Unknown preference loss_type: {loss_type}")
    if not pairs:
        raise ValueError("No DPO pairs provided")
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_acc = 0.0
    total_margin = 0.0
    total_rw = 0.0
    total_rl = 0.0
    total_kl_w = 0.0
    total_kl_l = 0.0
    total_nll = 0.0
    n = len(pairs)
    use_mean = length_normalize or loss_type == "simpo"

    for pair in pairs:
        segmented = "chosen_segments" in pair
        if segmented:
            # Exact two-pass gradient: score all windows without a graph, differentiate the loss
            # w.r.t. the summed log-probs, then backprop each window with that coefficient.
            n_tok_w = sum(int(s["actions"].numel()) for s in pair["chosen_segments"])
            n_tok_l = sum(int(s["actions"].numel()) for s in pair["rejected_segments"])
            with torch.no_grad():
                sum_w0, _, sum_l0, _ = _pair_policy_logps(model, pair, pad)
            sum_w = sum_w0.detach().float().requires_grad_(True)
            sum_l = sum_l0.detach().float().requires_grad_(True)
            mean_w = sum_w / n_tok_w
            mean_l = sum_l / n_tok_l
        else:
            sum_w, mean_w, sum_l, mean_l = _pair_policy_logps(model, pair, pad)
        pi_w = mean_w if use_mean else sum_w
        pi_l = mean_l if use_mean else sum_l
        ref_w = pair.get("ref_chosen_logp")
        ref_l = pair.get("ref_rejected_logp")
        has_ref = ref_w is not None and ref_l is not None
        if has_ref:
            ref_w = torch.as_tensor(ref_w, device=pi_w.device, dtype=torch.float32)
            ref_l = torch.as_tensor(ref_l, device=pi_l.device, dtype=torch.float32)
        if loss_type == "simpo":
            loss, acc, margin, rw, rl = simpo_loss(
                pi_w, pi_l, beta=beta, gamma=gamma, label_smoothing=label_smoothing
            )
        else:
            if not has_ref:
                raise ValueError(f"DPO pair {pair.get('id', '?')} is missing reference log-probs")
            loss, acc, margin, rw, rl = dpo_loss(
                pi_w, pi_l, ref_w, ref_l, beta=beta, label_smoothing=label_smoothing
            )
        nll_w = -mean_w
        if nll_weight > 0:
            loss = loss + nll_weight * nll_w
        if segmented:
            coef_w, coef_l = torch.autograd.grad(loss / n, [sum_w, sum_l], allow_unused=True)
            if coef_w is not None and coef_w.item() != 0.0:
                _backward_segments(model, pair["chosen_segments"], pad, coef_w.detach())
            if coef_l is not None and coef_l.item() != 0.0:
                _backward_segments(model, pair["rejected_segments"], pad, coef_l.detach())
        else:
            (loss / n).backward()
        total_loss += loss.item() / n
        total_acc += acc.item() / n
        total_margin += margin.item() / n
        total_rw += rw.item() / n
        total_rl += rl.item() / n
        total_nll += nll_w.item() / n
        if has_ref:
            total_kl_w += (ref_w - pi_w).detach().abs().item() / n
            total_kl_l += (ref_l - pi_l).detach().abs().item() / n

    clipped = clip_grads(*parameter_groups(model), max_norm=max_grad_norm)
    optimizer.step()
    return DpoMetrics(
        loss=total_loss,
        accuracy=total_acc,
        margin=total_margin,
        chosen_reward=total_rw,
        rejected_reward=total_rl,
        kl_chosen=total_kl_w,
        kl_rejected=total_kl_l,
        nll_chosen=total_nll,
        **clipped,
        **conditioning_snapshot(model),
    )
