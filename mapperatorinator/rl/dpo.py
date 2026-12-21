"""Direct Preference Optimization (DPO) for V32 osu!standard RLHF."""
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
):
    """Run one gradient-accumulated DPO step across a batch of preference pairs.

    Each element of `pairs` is a dict with keys:
      prefix, conditions, chosen, rejected, ref_chosen_logp, ref_rejected_logp
    When `length_normalize=True`, ref_*_logp must be mean per-token log-probs (recommended
    when chosen/rejected lengths differ so DPO does not reward shorter continuations).
    """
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
    n = len(pairs)

    for pair in pairs:
        sum_w, mean_w = sequence_logp(model, pair["prefix"], pair["conditions"], pair["chosen"], pad)
        sum_l, mean_l = sequence_logp(model, pair["prefix"], pair["conditions"], pair["rejected"], pad)
        pi_w = mean_w if length_normalize else sum_w
        pi_l = mean_l if length_normalize else sum_l
        ref_w = torch.as_tensor(pair["ref_chosen_logp"], device=pi_w.device, dtype=torch.float32)
        ref_l = torch.as_tensor(pair["ref_rejected_logp"], device=pi_l.device, dtype=torch.float32)
        loss, acc, margin, rw, rl = dpo_loss(
            pi_w, pi_l, ref_w, ref_l, beta=beta, label_smoothing=label_smoothing
        )
        (loss / n).backward()
        total_loss += loss.item() / n
        total_acc += acc.item() / n
        total_margin += margin.item() / n
        total_rw += rw.item() / n
        total_rl += rl.item() / n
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
        **clipped,
        **conditioning_snapshot(model),
    )
