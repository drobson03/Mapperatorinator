"""Direct Preference Optimization (DPO) and playfield decoding for V32 osu!standard RLHF."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import os
import wave

import numpy as np
import torch
from torch.nn import functional as F

from .event import ContextType, EventType as E
from .grpo import _clip_param_groups, _fusion_snapshot, forward, parameter_groups


@dataclass
class DpoMetrics:
    loss: float = 0.0
    accuracy: float = 0.0
    margin: float = 0.0
    chosen_reward: float = 0.0
    rejected_reward: float = 0.0
    kl_chosen: float = 0.0
    kl_rejected: float = 0.0
    nll_chosen: float = 0.0
    grad_norm: float = 0.0
    lora_grad_norm: float = 0.0
    proj_grad_norm: float = 0.0
    gate_grad_norm: float = 0.0
    gates: dict[str, float] = field(default_factory=dict)
    proj_norms: dict[str, float] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def _bezier_segment(pts, steps=16):
    pts = np.asarray(pts, dtype=float)
    if len(pts) <= 1:
        return pts
    if len(pts) == 2:
        ts = np.linspace(0.0, 1.0, max(2, steps))[:, None]
        return pts[0] * (1.0 - ts) + pts[1] * ts
    ts = np.linspace(0.0, 1.0, max(2, steps))
    out = np.empty((len(ts), 2), dtype=float)
    for idx, t in enumerate(ts):
        work = pts.copy()
        for k in range(len(pts) - 1, 0, -1):
            work[:k] = work[:k] * (1.0 - t) + work[1:k + 1] * t
        out[idx] = work[0]
    return out


def _circular_arc(pts, steps=24):
    a, b, c = np.asarray(pts[0], float), np.asarray(pts[1], float), np.asarray(pts[2], float)
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-4:
        return _bezier_segment(pts, steps=steps)
    a2, b2, c2 = np.dot(a, a), np.dot(b, b), np.dot(c, c)
    ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d
    uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d
    center = np.array([ux, uy])
    r = float(np.linalg.norm(a - center))
    ang_a = float(np.arctan2(a[1] - uy, a[0] - ux))
    ang_b = float(np.arctan2(b[1] - uy, b[0] - ux))
    ang_c = float(np.arctan2(c[1] - uy, c[0] - ux))
    # Choose the arc direction from a to c that passes through b.
    def norm_delta(src, dst):
        delta = (dst - src) % (2.0 * np.pi)
        return delta
    if norm_delta(ang_a, ang_b) <= norm_delta(ang_a, ang_c):
        span = norm_delta(ang_a, ang_c)
    else:
        span = norm_delta(ang_a, ang_c) - 2.0 * np.pi
    angles = ang_a + np.linspace(0.0, span, max(2, steps))
    return np.stack([ux + r * np.cos(angles), uy + r * np.sin(angles)], axis=1)


def _resample_polyline(poly, num_samples=24):
    if len(poly) < 2:
        return poly
    diffs = np.diff(poly, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    if total <= 1e-4:
        return poly[:1]
    targets = np.linspace(0.0, total, num_samples + 1)
    xs = np.interp(targets, cum, poly[:, 0])
    ys = np.interp(targets, cum, poly[:, 1])
    return np.stack([xs, ys], axis=1)


def _sample_slider_curve(curve_code, control_points, num_samples=24):
    pts = np.asarray(control_points, dtype=float)
    if len(pts) < 2:
        return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]
    if curve_code == "P" and len(pts) == 3:
        poly = _circular_arc(pts, steps=num_samples + 1)
    elif curve_code == "L":
        poly = pts
    else:
        # Split on duplicate (red) anchors for multi-segment Bezier paths.
        segments = []
        start = 0
        for i in range(1, len(pts)):
            if np.allclose(pts[i], pts[i - 1]):
                if i - start >= 2:
                    segments.append(_bezier_segment(pts[start:i], steps=16))
                start = i
        if len(pts) - start >= 2:
            segments.append(_bezier_segment(pts[start:], steps=16))
        poly = np.vstack(segments) if segments else pts
    resampled = _resample_polyline(poly, num_samples=num_samples)
    return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in resampled]


def decode_playfield(ids, tokenizer, data):
    """Decode V32 types-last tokens into full playfield objects (circles, sliders, spinners)."""
    x0, x1, y0, _ = data.position_range
    p = data.position_precision
    width = (x1 - x0) // p + 1

    time = None
    pos = None
    new_combo = False
    slider = None
    spinner_start = None
    objects = []
    errors = 0

    def flush_incomplete_slider():
        nonlocal slider, errors
        if slider is not None:
            errors += 1
            # Still render head as circle fallback so partial truncations at window end stay visible.
            if slider["anchors"]:
                pts = [(slider["x"], slider["y"])] + [(a[1], a[2]) for a in slider["anchors"]]
                curve = _sample_slider_curve(slider["anchors"][0][0], pts)
                end_ms = slider["last_anchor_ms"] or (slider["ms"] + 250)
                objects.append({
                    "kind": "slider",
                    "ms": slider["ms"],
                    "end_ms": max(slider["ms"] + 50, end_ms),
                    "x": slider["x"],
                    "y": slider["y"],
                    "slides": 1,
                    "new_combo": slider["new_combo"],
                    "curve": curve,
                })
            else:
                objects.append({
                    "kind": "circle",
                    "ms": slider["ms"],
                    "end_ms": slider["ms"],
                    "x": slider["x"],
                    "y": slider["y"],
                    "new_combo": slider["new_combo"],
                })
            slider = None

    for token in ids:
        if token in (tokenizer.context_eos[ContextType.MAP], tokenizer.eos_id):
            break
        try:
            event = tokenizer.decode(token)
        except ValueError:
            errors += 1
            continue
        et = event.type
        val = event.value
        if et == E.TIME_SHIFT:
            time = val * 10
        elif et == E.POS:
            pos = (x0 + val % width * p, y0 + val // width * p)
        elif et == E.POS_REFINE and pos is not None:
            r = data.position_refinement
            n = p // r
            pos = (pos[0] + val % n * r, pos[1] + val // n * r)
        elif et == E.NEW_COMBO:
            new_combo = True
        elif et == E.CIRCLE:
            flush_incomplete_slider()
            if time is None or pos is None:
                errors += 1
            else:
                objects.append({
                    "kind": "circle",
                    "ms": time,
                    "end_ms": time,
                    "x": pos[0],
                    "y": pos[1],
                    "new_combo": new_combo,
                })
            time = pos = None
            new_combo = False
        elif et == E.SLIDER_HEAD:
            flush_incomplete_slider()
            if time is None or pos is None:
                errors += 1
            else:
                slider = {
                    "ms": time,
                    "x": pos[0],
                    "y": pos[1],
                    "new_combo": new_combo,
                    "anchors": [],
                    "last_anchor_ms": None,
                }
            time = pos = None
            new_combo = False
        elif et in (E.BEZIER_ANCHOR, E.PERFECT_ANCHOR, E.CATMULL_ANCHOR, E.RED_ANCHOR):
            if slider is not None and pos is not None:
                code = {
                    E.BEZIER_ANCHOR: "B",
                    E.PERFECT_ANCHOR: "P",
                    E.CATMULL_ANCHOR: "C",
                    E.RED_ANCHOR: "B",
                }[et]
                slider["anchors"].append((code, pos[0], pos[1]))
                if et == E.RED_ANCHOR:
                    slider["anchors"].append(("B", pos[0], pos[1]))
            else:
                errors += 1
            pos = None
        elif et == E.LAST_ANCHOR:
            if slider is not None:
                if pos is not None and slider["last_anchor_ms"] is None:
                    slider["anchors"].append(("B", pos[0], pos[1]))
                if time is not None:
                    slider["last_anchor_ms"] = time
            else:
                errors += 1
            time = pos = None
        elif et == E.SLIDER_END:
            if slider is not None and time is not None:
                anchors = slider["anchors"]
                if not anchors and pos is not None:
                    anchors = [("L", pos[0], pos[1])]
                if anchors:
                    pts = [(slider["x"], slider["y"])] + [(a[1], a[2]) for a in anchors]
                    curve = _sample_slider_curve(anchors[0][0], pts)
                    total_dur = max(50, time - slider["ms"])
                    span_dur = (slider["last_anchor_ms"] - slider["ms"]) if slider["last_anchor_ms"] else total_dur
                    slides = max(1, int(round(total_dur / max(20, span_dur)))) if span_dur > 0 else 1
                    objects.append({
                        "kind": "slider",
                        "ms": slider["ms"],
                        "end_ms": max(slider["ms"] + 50, time),
                        "x": slider["x"],
                        "y": slider["y"],
                        "slides": min(slides, 16),
                        "new_combo": slider["new_combo"],
                        "curve": curve,
                    })
                else:
                    errors += 1
                slider = None
            else:
                errors += 1
            time = pos = None
        elif et == E.SPINNER:
            flush_incomplete_slider()
            if time is not None:
                spinner_start = (time, new_combo)
            else:
                errors += 1
            time = pos = None
            new_combo = False
        elif et == E.SPINNER_END:
            if spinner_start is not None and time is not None:
                objects.append({
                    "kind": "spinner",
                    "ms": spinner_start[0],
                    "end_ms": max(spinner_start[0] + 100, time),
                    "x": 256,
                    "y": 192,
                    "new_combo": spinner_start[1],
                })
                spinner_start = None
            else:
                errors += 1
            time = pos = None

    flush_incomplete_slider()
    return objects, errors


def write_wav_segment(path, wave_tensor, *, sample_rate=16000, start_ms=0, end_ms=None):
    """Write a mono 16-bit PCM WAV slice for browser playback."""
    audio = wave_tensor.detach().cpu().float().reshape(-1).numpy()
    start_idx = max(0, int(round(start_ms * sample_rate / 1000.0)))
    end_idx = len(audio) if end_ms is None else min(len(audio), int(round(end_ms * sample_rate / 1000.0)))
    segment = audio[start_idx:max(start_idx + 1, end_idx)]
    peak = float(np.max(np.abs(segment))) if len(segment) else 0.0
    if peak > 1.0:
        segment = segment / peak
    pcm = np.clip(segment * 32767.0, -32768.0, 32767.0).astype(np.int16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return start_idx * 1000.0 / sample_rate, len(segment) * 1000.0 / sample_rate


def _atempo_chain(speed):
    """Build valid ffmpeg atempo filter chain (each stage in [0.5, 2.0])."""
    filters = []
    remaining = float(speed)
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    if abs(remaining - 1.0) > 1e-4:
        filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)


def extract_hq_audio_segment(
    path,
    source_audio_path,
    *,
    start_ms,
    end_ms,
    speed=1.0,
    fallback_wave=None,
    fallback_sample_rate=16000,
    fallback_start_ms=0,
    fallback_end_ms=None,
):
    """Extract a lossless full-quality stereo WAV slice from the original song via ffmpeg.

    Uses post-input `-ss` for sample-accurate seeking and PCM WAV output so browser
    playback has zero codec padding delay. Falls back to `write_wav_segment` if the
    source file or ffmpeg is unavailable.
    """
    path = Path(path)
    src = Path(source_audio_path) if source_audio_path else None
    duration_ms = max(100.0, float(end_ms) - float(start_ms))
    if src and src.is_file() and shutil.which("ffmpeg"):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Convert output timeline (possibly speed-augmented) back to original file seconds.
        src_start_s = max(0.0, float(start_ms) * float(speed) / 1000.0)
        src_dur_s = max(0.1, duration_ms * float(speed) / 1000.0)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ss",
            f"{src_start_s:.6f}",
            "-t",
            f"{src_dur_s:.6f}",
            "-vn",
        ]
        atempo = _atempo_chain(speed)
        if atempo:
            cmd.extend(["-filter:a", atempo])
        cmd.extend(["-c:a", "pcm_s16le"])
        with TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp) / path.name
            res = subprocess.run(cmd + [str(temp)], capture_output=True, text=True)
            if res.returncode == 0 and temp.is_file() and temp.stat().st_size > 44:
                with wave.open(str(temp), "rb") as handle:
                    actual_dur_ms = handle.getnframes() * 1000.0 / max(1, handle.getframerate())
                os.replace(temp, path)
                return float(fallback_start_ms), actual_dur_ms
    if fallback_wave is None:
        raise RuntimeError(f"Failed to extract HQ audio from {source_audio_path} and no fallback wave provided")
    return write_wav_segment(
        path,
        fallback_wave,
        sample_rate=fallback_sample_rate,
        start_ms=fallback_start_ms,
        end_ms=fallback_end_ms,
    )


def _filter_top_p(logits, top_p):
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = sorted_logits.softmax(dim=-1)
    cum_probs = probs.cumsum(dim=-1)
    remove = cum_probs > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    filtered = sorted_logits.masked_fill(remove, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, sorted_idx, filtered)


@torch.no_grad()
def sample_candidates(
    model,
    prefix,
    conditions,
    tokenizer,
    count,
    length,
    *,
    temperature=1.0,
    top_p=0.95,
    generator=None,
):
    """Sample diverse MAP continuations with temperature and nucleus (top-p) filtering."""
    from transformers.modeling_outputs import BaseModelOutput

    ids = prefix.expand(count, -1)
    done = torch.zeros(count, device=ids.device, dtype=torch.bool)
    lengths = torch.zeros_like(done, dtype=torch.long)
    for step in range(length):
        out = forward(model, prefix if not step else ids, conditions, tokenizer.pad_id)
        if not step:
            hidden = out.encoder_last_hidden_state.expand(count, -1, -1)
            conditions = {"encoder_outputs": BaseModelOutput(last_hidden_state=hidden)}
        logits = out.logits[:, -1].float().expand(count, -1)
        if temperature != 1.0:
            logits = logits / temperature
        logits = _filter_top_p(logits, top_p)
        token = torch.multinomial(logits.softmax(-1), 1, generator=generator)
        ids = torch.cat((ids, token), dim=1)
        lengths += ~done
        done |= token[:, 0].eq(tokenizer.eos_id) | token[:, 0].eq(tokenizer.context_eos[ContextType.MAP])
        if done.all():
            break
    return [row[prefix.size(1):prefix.size(1) + n] for row, n in zip(ids, lengths.tolist())]


def sequence_logp(model, prefix, conditions, actions, pad):
    """Differentiable sum and mean log-probability of an action sequence under model."""
    ids = torch.cat((prefix, actions[None, :-1]), dim=1)
    logits = forward(model, ids, conditions, pad).logits[0, -len(actions):]
    lp = logits.float().log_softmax(-1)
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
    lora_params, proj_params, gate_params = parameter_groups(model)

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

    total_grad, lora_grad, proj_grad, gate_grad = _clip_param_groups(
        lora_params, proj_params, gate_params, max_norm=max_grad_norm
    )
    optimizer.step()
    gates, proj_norms = _fusion_snapshot(model)
    return DpoMetrics(
        loss=total_loss,
        accuracy=total_acc,
        margin=total_margin,
        chosen_reward=total_rw,
        rejected_reward=total_rl,
        kl_chosen=total_kl_w,
        kl_rejected=total_kl_l,
        nll_chosen=total_nll,
        grad_norm=total_grad,
        lora_grad_norm=lora_grad,
        proj_grad_norm=proj_grad,
        gate_grad_norm=gate_grad,
        gates=gates,
        proj_norms=proj_norms,
    )
