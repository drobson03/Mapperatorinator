"""Group-relative policy updates for V32 osu!standard MAP continuations."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from math import cos, dist, exp, log1p, pi, sqrt
from pathlib import Path
from statistics import mean, median

import torch
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput

from mapperatorinator.atomic_io import atomic_write
from mapperatorinator.event import ContextType, EventType as E
from mapperatorinator.inference.cache_utils import get_cache
from mapperatorinator.inference.compiled_decode import CUDAGraphDecoder, _reset_cache
from mapperatorinator.rl.playfield import PositionDecoder, map_events
from mapperatorinator.beatmap.metrics import compute_window_metrics, sr_pp_reward

STATE_FILENAME = "grpo_state.pt"
REF_ANCHOR_FILENAME = "ref_anchor.pt"
STATE_VERSION = 1

# Batch entries that are model inputs (plus optional audio metadata consumed by song-level features).
AUDIO_META_KEYS = ("audio_path", "window_start_ms", "audio_speed")
MODEL_CONDITION_KEYS = ("frames", "difficulty", "diff_params", *AUDIO_META_KEYS)
# Condition entries consumed by `forward` / reward / feature code rather than passed to the model.
CONTROL_KEYS = ("aux_features", "active_aux", "active_diff_cond", "target_sr", *AUDIO_META_KEYS)
REWARD_KEYS = (
    "total", "timing", "density", "flow", "variety", "rhythm",
    "sr", "pp", "sr_err", "sr_abs_err", "pp_err", "fast_rate", "stack_rate", "penalty", "valid",
)


@dataclass(frozen=True)
class Hit:
    ms: int
    x: int
    y: int
    kind: str
    end_ms: int | None = None
    end_x: int | None = None
    end_y: int | None = None
    slides: int = 1
    curve: tuple[tuple[float, float], ...] | None = None
    curve_type: str = "B"

    @property
    def tail_ms(self) -> int:
        return self.ms if self.end_ms is None else self.end_ms

    @property
    def tail_x(self) -> int:
        return self.x if self.end_x is None else self.end_x

    @property
    def tail_y(self) -> int:
        return self.y if self.end_y is None else self.end_y


@dataclass
class OptimMetrics:
    """Loss, per-group gradient norms, and gate/projection snapshots after an optimizer step."""
    loss: float = 0.0
    grad_norm: float = 0.0
    lora_grad_norm: float = 0.0
    proj_grad_norm: float = 0.0
    gate_grad_norm: float = 0.0
    gates: dict[str, float] = field(default_factory=dict)
    proj_norms: dict[str, float] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class UpdateMetrics(OptimMetrics):
    updated: bool = False
    kl: float = 0.0
    clip_frac: float = 0.0

    def __bool__(self):
        return self.updated


@dataclass
class SftMetrics(OptimMetrics):
    tokens: int = 0


def model_conditions(batch):
    return {k: v for k, v in batch.items() if k in MODEL_CONDITION_KEYS}


def base_conditions(conditions):
    """Conditions for the stock model: no auxiliary fusion, difficulty conditioning, or control keys."""
    return {k: v for k, v in conditions.items() if k not in CONTROL_KEYS and k != "diff_params"}


def target_sr_of(conditions):
    if "difficulty" not in conditions:
        return None
    return float(conditions["difficulty"].detach().cpu().reshape(-1)[0].item())


@torch.no_grad()
def encode_conditions(encoder, conditions, features=None):
    """Run the frozen V32 encoder once, keeping inputs for trainable fusion and difficulty conditioning."""
    if features is not None and features.names:
        feat_kwargs = {}
        if "audio_path" in conditions:
            feat_kwargs["audio_paths"] = conditions["audio_path"]
        if "window_start_ms" in conditions:
            feat_kwargs["window_starts_ms"] = conditions["window_start_ms"]
        if "audio_speed" in conditions:
            feat_kwargs["audio_speeds"] = conditions["audio_speed"]
        auxiliary = features(conditions["frames"], **feat_kwargs)
    else:
        auxiliary = None
    diff_params = conditions.get("diff_params")
    # difficulty is decoder-side metadata (SR targeting); diff_params feed the trainable conditioning below.
    skip = ("diff_params", "difficulty", *AUDIO_META_KEYS)
    enc_inputs = {k: v for k, v in conditions.items() if k not in skip}
    with torch.no_grad(), autocast_ctx(conditions["frames"].device):
        encoded = encoder(**enc_inputs, return_dict=True)
    result = {"encoder_outputs": encoded}
    if auxiliary is not None:
        result["aux_features"] = auxiliary
    if diff_params is not None:
        result["diff_params"] = diff_params
    return result


_SLIDER_ANCHOR_CODES = {
    E.BEZIER_ANCHOR: "B",
    E.PERFECT_ANCHOR: "P",
    E.CATMULL_ANCHOR: "C",
    E.RED_ANCHOR: "B",
}


def hits(ids, tokenizer, data):
    """Decode V32 types-last hit objects including full slider paths, durations, repeats, and tails."""
    positions = PositionDecoder(data)
    time = pos = None
    slider = None
    result = []
    errors = 0

    def finalize_slider(end_time=None, extra_pos=None, *, is_eof=False):
        nonlocal slider, errors
        if slider is None:
            return
        anchors = list(slider["anchors"])
        if not anchors and extra_pos is not None:
            anchors.append(("L", extra_pos[0], extra_pos[1]))
        if not is_eof and end_time is None:
            errors += 1
        ms = slider["ms"]
        x, y = slider["x"], slider["y"]
        if anchors:
            pts = [(x, y)] + [(ax, ay) for _, ax, ay in anchors]
            ctype = anchors[0][0]
            last_ms = slider["last_anchor_ms"]
            if end_time is not None:
                end_ms = max(ms + 20, end_time)
            elif last_ms is not None:
                end_ms = max(ms + 20, last_ms)
            else:
                end_ms = None
            if end_ms is not None:
                total_dur = end_ms - ms
                span_dur = (last_ms - ms) if (last_ms is not None and last_ms > ms) else total_dur
                slides = max(1, min(16, int(round(total_dur / max(20, span_dur)))))
            else:
                slides = 1
            tail_x, tail_y = (x, y) if (slides % 2 == 0) else pts[-1]
            result.append(Hit(
                ms, x, y, "slider_head",
                end_ms=end_ms,
                end_x=int(round(tail_x)),
                end_y=int(round(tail_y)),
                slides=slides,
                curve=tuple((float(px), float(py)) for px, py in pts),
                curve_type=ctype,
            ))
        else:
            result.append(Hit(ms, x, y, "slider_head"))
        slider = None

    for event in map_events(ids, tokenizer):
        if event is None:
            errors += 1
            continue
        et = event.type
        value = event.value
        if et == E.TIME_SHIFT:
            time = value * 10
            pos = None
        elif et == E.POS:
            pos = positions.pos(value)
        elif et == E.POS_REFINE and pos is not None:
            pos = positions.refine(pos, value)
        elif et == E.CIRCLE:
            finalize_slider(is_eof=False)
            if time is None or pos is None:
                errors += 1
            else:
                result.append(Hit(time, *pos, et.value))
            time = pos = None
        elif et == E.SLIDER_HEAD:
            finalize_slider(is_eof=False)
            if time is None or pos is None:
                errors += 1
            else:
                slider = {
                    "ms": time,
                    "x": pos[0],
                    "y": pos[1],
                    "anchors": [],
                    "last_anchor_ms": None,
                }
            time = pos = None
        elif et in _SLIDER_ANCHOR_CODES:
            if slider is not None and pos is not None:
                slider["anchors"].append((_SLIDER_ANCHOR_CODES[et], pos[0], pos[1]))
                if et == E.RED_ANCHOR:
                    slider["anchors"].append(("B", pos[0], pos[1]))
            pos = None
        elif et == E.LAST_ANCHOR:
            if slider is not None:
                if pos is not None and slider["last_anchor_ms"] is None:
                    slider["anchors"].append(("B", pos[0], pos[1]))
                if time is not None:
                    slider["last_anchor_ms"] = time
            time = pos = None
        elif et == E.SLIDER_END:
            if slider is not None and time is not None:
                finalize_slider(end_time=time, extra_pos=pos, is_eof=False)
            else:
                errors += 1
            time = pos = None
        elif et == E.SPINNER:
            finalize_slider(is_eof=False)
            time = pos = None
        elif et == E.SPINNER_END:
            time = pos = None

    finalize_slider(is_eof=True)
    return result, errors


def movement(notes):
    return [dist((a.tail_x, a.tail_y), (b.x, b.y)) / max(1, b.ms - a.tail_ms)
            for a, b in zip(notes, notes[1:])]


def _cs_from_diff_params(diff_params, default: float = 4.0) -> float:
    if diff_params is None:
        return default
    vals = diff_params.detach().cpu().reshape(-1).tolist() if hasattr(diff_params, "detach") else list(diff_params)
    return float(vals[0]) if vals else default


def _circle_radius(cs: float) -> float:
    return max(12.0, 54.4 - 4.48 * float(cs))


def _overlap_kernel(d: float, radius: float) -> float:
    """Smooth [0, 1] circle overlap: 1.0 at 0px, 0.5 at 1R, 0.0 at >=2R (non-overlapping)."""
    return max(0.0, 1.0 - d / (2.0 * radius))


def rhythm_stacking_metrics(notes, *, cs: float = 4.0, fast_ms: int = 140, recent_ms: int = 750):
    """Measure fast-gap burst rates plus radius-aware general stacking/overlap across ALL gaps."""
    n = len(notes)
    radius = _circle_radius(cs)
    if n < 2:
        return dict(
            fast_rate=0.0,
            stack_rate=0.0,
            consec_overlap=0.0,
            recent_overlap=0.0,
            max_overlap_run=1 if n else 0,
            med_spacing_r=0.0,
            doubles=0.0,
            triples=0.0,
            streams=0.0,
        )

    n_gaps = n - 1
    n_fast = 0
    n_overlap_1r = 0
    consec_ov_sum = 0.0
    recent_ov_sum = 0.0
    spacings_r = []
    cur_fast = 0
    cur_ov = 1
    max_overlap_run = 1
    runs = {2: 0, 3: 0, 4: 0}

    for i in range(1, n):
        a, b = notes[i - 1], notes[i]
        dt = b.ms - a.ms
        dt_tail = b.ms - a.tail_ms
        d_head = dist((a.x, a.y), (b.x, b.y))
        d_tail = dist((a.tail_x, a.tail_y), (b.x, b.y))
        d_eff = min(d_head, d_tail)
        spacings_r.append(d_tail / radius)
        ov = _overlap_kernel(d_eff, radius)
        consec_ov_sum += ov
        if d_eff < radius:
            n_overlap_1r += 1
        if d_eff < 1.5 * radius:
            cur_ov += 1
            if cur_ov > max_overlap_run:
                max_overlap_run = cur_ov
        else:
            cur_ov = 1

        # Worst overlap against head or tail of any of the previous 4 objects still visible within recent_ms.
        best_recent = ov if dt_tail <= recent_ms else 0.0
        for j in range(max(0, i - 4), i - 1):
            pj = notes[j]
            if b.ms - pj.tail_ms <= recent_ms:
                dj = min(dist((pj.x, pj.y), (b.x, b.y)), dist((pj.tail_x, pj.tail_y), (b.x, b.y)))
                best_recent = max(best_recent, _overlap_kernel(dj, radius))
        recent_ov_sum += best_recent

        if 0 < dt <= fast_ms:
            n_fast += 1
            cur_fast += 1
        elif cur_fast > 0:
            run_len = cur_fast + 1
            runs[2 if run_len == 2 else 3 if run_len == 3 else 4] += 1
            cur_fast = 0
    if cur_fast > 0:
        run_len = cur_fast + 1
        runs[2 if run_len == 2 else 3 if run_len == 3 else 4] += 1

    return dict(
        fast_rate=n_fast / n_gaps,
        stack_rate=n_overlap_1r / n_gaps,
        consec_overlap=consec_ov_sum / n_gaps,
        recent_overlap=recent_ov_sum / n_gaps,
        max_overlap_run=max_overlap_run,
        med_spacing_r=median(spacings_r),
        doubles=runs[2] / n,
        triples=runs[3] / n,
        streams=runs[4] / n,
    )


def rhythm_stacking_score(notes, target, *, cs: float = 4.0):
    """Bounded (0, 1] score penalizing excess burst spam and general circle stacking/overlap (all gaps, <2R)."""
    cand = rhythm_stacking_metrics(notes, cs=cs)
    ref = rhythm_stacking_metrics(target, cs=cs)

    # Penalize unsolicited fast-gap (<=140ms) burst/stream spam harder than sparser rhythms.
    fast_over = max(0.0, cand["fast_rate"] - ref["fast_rate"])
    fast_under = max(0.0, ref["fast_rate"] - cand["fast_rate"])
    burst_score = exp(-(1.5 * fast_over + 0.6 * fast_under) / 0.12)

    # Smooth radius-aware overlap penalty across ALL gaps + recent 4-hit window (blocks 0px -> 20px loophole).
    consec_over = max(0.0, cand["consec_overlap"] - ref["consec_overlap"])
    consec_under = max(0.0, ref["consec_overlap"] - cand["consec_overlap"])
    recent_over = max(0.0, cand["recent_overlap"] - ref["recent_overlap"])
    recent_under = max(0.0, ref["recent_overlap"] - cand["recent_overlap"])
    stack_score = (
        exp(-(2.0 * consec_over + 0.5 * consec_under) / 0.08)
        * exp(-(1.5 * recent_over + 0.4 * recent_under) / 0.10)
    )
    excess_ov_run = max(0, cand["max_overlap_run"] - max(2, ref["max_overlap_run"]))
    if excess_ov_run > 0:
        stack_score *= exp(-0.4 * excess_ov_run)

    # Match double / triple / 4+ stream rates per hit.
    run_err = (
        abs(cand["doubles"] - ref["doubles"])
        + abs(cand["triples"] - ref["triples"])
        + 1.5 * abs(cand["streams"] - ref["streams"])
    )
    run_score = exp(-run_err / 0.10)

    rhythm = (burst_score ** 0.35) * (stack_score ** 0.45) * (run_score ** 0.20)
    spacing_score = exp(-abs(log1p(cand["med_spacing_r"]) - log1p(ref["med_spacing_r"])) / 0.35)
    return rhythm, spacing_score, cand["fast_rate"], cand["stack_rate"]


def is_truncated(actions, tokenizer, max_length: int) -> bool:
    """True when a rollout hit the token budget without emitting EOS or MAP_EOS."""
    seq = actions.tolist() if hasattr(actions, "tolist") else list(actions)
    if len(seq) < max_length or not seq:
        return False
    stop_ids = {tokenizer.eos_id, tokenizer.context_eos[ContextType.MAP]}
    return seq[-1] not in stop_ids


def _clip_to_shared_span(notes, target, *, truncated: bool):
    """Align token-truncated rollouts and references onto their shared musical time span.

    Candidates with more sliders consume more tokens per hit and reach an earlier song
    timestamp within a fixed token budget. Clipping both sequences to
    ``min(notes[-1].tail_ms, target[-1].tail_ms) + 20`` prevents penalizing sliders for
    unreached later audio while keeping premature MAP_EOS (``truncated=False``) penalized.
    """
    if not truncated or len(notes) < 2 or len(target) < 2:
        return notes, target, False
    cutoff_ms = min(notes[-1].tail_ms, target[-1].tail_ms) + 20
    notes_c = [h for h in notes if h.ms <= cutoff_ms]
    target_c = [h for h in target if h.ms <= cutoff_ms]
    if len(notes_c) < 2 or len(target_c) < 2:
        return notes, target, False
    return notes_c, target_c, len(target_c) < len(target)


def reward_breakdown(
    notes,
    errors,
    target,
    *,
    diff_params=None,
    target_sr=None,
    ref_metrics=None,
    use_rosu=True,
    truncated=False,
):
    """Bounded proxies + exact rosu_pp_py SR/PP/strain calibration relative to the reference window."""
    result = dict.fromkeys(REWARD_KEYS, 0.0)
    if not notes or not target:
        return result | {"total": -1.0, "penalty": 1.0}
    notes_eval, target_eval, ref_clipped = _clip_to_shared_span(notes, target, truncated=truncated)
    # One-to-one onset matching within two 10 ms ticks.
    i = matches = 0
    for note in notes_eval:
        while i < len(target_eval) and target_eval[i].ms < note.ms - 20:
            i += 1
        if i < len(target_eval) and abs(target_eval[i].ms - note.ms) <= 20:
            matches += 1
            i += 1
    timing = 2 * matches / (len(notes_eval) + len(target_eval))
    density = min(len(notes_eval), len(target_eval)) / max(len(notes_eval), len(target_eval))
    cs = _cs_from_diff_params(diff_params)
    rhythm, spacing_score, fast_rate, stack_rate = rhythm_stacking_score(notes_eval, target_eval, cs=cs)
    speeds, expected = movement(notes_eval), movement(target_eval)
    speed_flow = 1 / (1 + abs(mean(speeds or [0]) - mean(expected or [0])))
    flow = 0.5 * speed_flow + 0.5 * spacing_score
    patterns = lambda seq: {(a.kind, b.kind, round((b.ms - a.ms) / 20))
                            for a, b in zip(seq, seq[1:])}
    a, b = patterns(notes_eval), patterns(target_eval)
    variety = len(a & b) / max(1, len(a | b))
    errors += sum(not (0 <= h.x <= 512 and 0 <= h.y <= 384) for h in notes)
    errors += sum(b.ms <= a.ms for a, b in zip(notes, notes[1:]))
    penalty = min(1.0, errors / len(notes))

    result.update(
        timing=timing,
        density=density,
        flow=flow,
        variety=variety,
        rhythm=rhythm,
        fast_rate=fast_rate,
        stack_rate=stack_rate,
        penalty=penalty,
        valid=1.0,
    )

    rosu = None
    if use_rosu and len(notes_eval) >= 2 and len(target_eval) >= 2:
        ref_m = (
            ref_metrics
            if (ref_metrics is not None and not ref_clipped)
            else compute_window_metrics(target_eval, diff_params=diff_params)
        )
        cand_m = compute_window_metrics(notes_eval, diff_params=diff_params) if ref_m is not None else None
        if ref_m is not None and cand_m is not None:
            rosu = sr_pp_reward(cand_m, ref_m, target_sr=target_sr)

    if rosu is not None:
        result.update(sr=rosu["sr_score"], pp=rosu["pp_score"],
                      sr_err=rosu["sr_err"], sr_abs_err=rosu["sr_abs_err"], pp_err=rosu["pp_err"])
        result["total"] = (
            .25 * timing
            + .12 * density
            + .12 * flow
            + .08 * variety
            + .13 * rhythm
            + .18 * result["sr"]
            + .12 * result["pp"]
            - penalty
        )
    else:
        result["total"] = (
            .38 * timing
            + .17 * density
            + .17 * flow
            + .12 * variety
            + .16 * rhythm
            - penalty
        )
    return result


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
    return prefix, model_conditions(batch), target


def sft_window(batch, tokenizer=None, *, map_only=False):
    """Trim decoder inputs and labels to the last supervised target token in the window.

    When ``map_only=True`` (requires ``tokenizer``), mask out labels before ``MAP_SOS``
    (TIMING tokens, which are generated by the base model at inference) and after ``MAP_EOS``
    (empty SV boilerplate), keeping rest windows (single ``MAP_EOS`` label) intact.
    """
    labels = batch["labels"].clone() if map_only else batch["labels"]
    decoder_input_ids = batch["decoder_input_ids"]
    if map_only:
        if tokenizer is None:
            raise ValueError("sft_window(..., map_only=True) requires tokenizer")
        map_sos = tokenizer.context_sos[ContextType.MAP]
        map_eos = tokenizer.context_eos[ContextType.MAP]
        sos_pos = (decoder_input_ids[0] == map_sos).nonzero(as_tuple=False)
        if sos_pos.numel() == 0:
            return None
        start = int(sos_pos[0].item())
        labels[:, :start] = -100
        eos_pos = (labels[0, start:] == map_eos).nonzero(as_tuple=False)
        if eos_pos.numel() > 0:
            stop = start + int(eos_pos[0].item()) + 1
            labels[:, stop:] = -100
    valid = labels[0].ne(-100).nonzero(as_tuple=False)
    min_valid = 1 if map_only else 2
    if valid.numel() < min_valid:
        return None
    end = int(valid[-1].item()) + 1
    decoder_input_ids = decoder_input_ids[:, :end]
    return decoder_input_ids, labels[:, :end], model_conditions(batch)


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
        if getattr(fusion, "frame_gates", None) is not None:
            proj_params.extend(p for p in fusion.frame_gates.parameters() if p.requires_grad)
        if getattr(fusion, "temporal_block", None) is not None:
            proj_params.extend(p for p in fusion.temporal_block.parameters() if p.requires_grad)
        gate_params.extend(p for p in fusion.gates.parameters() if p.requires_grad)
        temporal_gate = getattr(fusion, "temporal_gate", None)
        if temporal_gate is not None and temporal_gate.requires_grad:
            gate_params.append(temporal_gate)
    diff_cond = getattr(model, "diff_cond", None)
    if diff_cond is not None:
        proj_params.extend(p for p in diff_cond.net.parameters() if p.requires_grad)
        proj_params.extend(p for p in diff_cond.norm.parameters() if p.requires_grad)
        if diff_cond.gate.requires_grad:
            gate_params.append(diff_cond.gate)
    extra_ids = {id(p) for p in proj_params} | {id(p) for p in gate_params}
    lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in extra_ids]
    return lora_params, proj_params, gate_params


def _named_groups(model, lr, proj_lr, gate_lr, *, include_lora=True):
    """(name, params, lr) for each non-empty trainable component."""
    lora_params, proj_params, gate_params = parameter_groups(model)
    specs = (
        ("lora", lora_params if include_lora else [], lr),
        ("fusion_proj", proj_params, proj_lr),
        ("fusion_gate", gate_params, gate_lr),
    )
    return [(name, params, group_lr) for name, params, group_lr in specs if params]


def build_optimizer(model, lr=1e-5, proj_lr=1e-4, gate_lr=1e-3):
    """Create AdamW with separate learning rates for LoRA, fusion projections, and gates."""
    groups = [{"name": name, "params": params, "lr": group_lr}
              for name, params, group_lr in _named_groups(model, lr, proj_lr, gate_lr)]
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


def _clip_param_groups(lora_params, proj_params, gate_params, max_norm=1.0):
    """Clip LoRA, fusion projections, and scalar gates independently so gates cannot throttle matrices."""
    norms = [
        float(torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)) if params else 0.0
        for params in (lora_params, proj_params, gate_params)
    ]
    return (sqrt(sum(n ** 2 for n in norms)), *norms)


def clip_grads(lora_params, proj_params, gate_params, max_norm=1.0):
    """`_clip_param_groups` as OptimMetrics keyword arguments."""
    total, lora, proj, gate = _clip_param_groups(lora_params, proj_params, gate_params, max_norm)
    return {"grad_norm": total, "lora_grad_norm": lora, "proj_grad_norm": proj, "gate_grad_norm": gate}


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

    specs = _named_groups(model, lr, proj_lr, gate_lr, include_lora=target == "all")
    if not specs:
        raise ValueError("No trainable parameters selected for SFT warm-up")
    decay = {name: 0.0 if name == "fusion_gate" else weight_decay for name, _, _ in specs}

    if optim == "adamw":
        optimizers = [torch.optim.AdamW([
            {"name": name, "params": params, "lr": group_lr, "weight_decay": decay[name]}
            for name, params, group_lr in specs
        ])]
    else:
        muon_groups = []
        adam_groups = []
        for name, params, group_lr in specs:
            matrix_params = [p for p in params if p.ndim == 2]
            other_params = [p for p in params if p.ndim != 2]
            if matrix_params:
                muon_groups.append({"name": name, "params": matrix_params, "lr": group_lr, "weight_decay": decay[name]})
            if other_params:
                adam_groups.append({"name": name, "params": other_params, "lr": group_lr, "weight_decay": 0.0})
        optimizers = []
        if muon_groups:
            optimizers.append(torch.optim.Muon(muon_groups, adjust_lr_fn="match_rms_adamw"))
        if adam_groups:
            optimizers.append(torch.optim.AdamW(adam_groups))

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


@dataclass(frozen=True)
class SoftTargetSpec:
    """Distance-aware local label smoothing for TIME_SHIFT (+/-1 tick) and POS (4-connected grid neighbors)."""
    time_range: tuple[int, int] | None = None
    pos_range: tuple[int, int] | None = None
    pos_width: int = 0
    time_alpha: float = 0.10
    pos_alpha: float = 0.16


def build_soft_target_spec(tokenizer, data_args, *, time_alpha: float = 0.10, pos_alpha: float = 0.16):
    event_start = getattr(tokenizer, "event_start", None) or {}
    event_end = getattr(tokenizer, "event_end", None) or {}
    time_range = (
        (int(event_start[E.TIME_SHIFT]), int(event_end[E.TIME_SHIFT]))
        if E.TIME_SHIFT in event_start and E.TIME_SHIFT in event_end
        else None
    )
    pos_range = (
        (int(event_start[E.POS]), int(event_end[E.POS]))
        if E.POS in event_start and E.POS in event_end
        else None
    )
    pos_width = PositionDecoder(data_args).width if pos_range is not None else 0
    if time_range is None and pos_range is None:
        return None
    return SoftTargetSpec(
        time_range=time_range,
        pos_range=pos_range,
        pos_width=pos_width,
        time_alpha=time_alpha,
        pos_alpha=pos_alpha,
    )


def _per_token_sft_nll(flat_logits, flat_labels, soft_targets: SoftTargetSpec | None = None):
    """Per-token cross-entropy, optionally with local distance-aware smoothing on TIME_SHIFT and POS."""
    if soft_targets is None or (soft_targets.time_range is None and soft_targets.pos_range is None):
        return F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="none")
    log_p = F.log_softmax(flat_logits, dim=-1)
    valid = flat_labels.ne(-100)
    safe_labels = flat_labels.clamp_min(0)
    exact_nll = -log_p.gather(1, safe_labels[:, None]).squeeze(1)
    loss = exact_nll.clone()

    if soft_targets.time_range is not None and soft_targets.time_alpha > 0.0:
        ts_start, ts_end = soft_targets.time_range
        is_ts = valid & (flat_labels >= ts_start) & (flat_labels < ts_end)
        if is_ts.any():
            idx = is_ts.nonzero(as_tuple=False).squeeze(1)
            lbl = flat_labels[idx]
            has_l = lbl > ts_start
            has_r = (lbl + 1) < ts_end
            lp_l = log_p[idx, (lbl - 1).clamp(ts_start, ts_end - 1)]
            lp_r = log_p[idx, (lbl + 1).clamp(ts_start, ts_end - 1)]
            nbr_sum = torch.where(has_l, lp_l, 0.0) + torch.where(has_r, lp_r, 0.0)
            nbr_cnt = has_l.to(log_p.dtype) + has_r.to(log_p.dtype)
            alpha = float(soft_targets.time_alpha)
            smooth_nll = (1.0 - alpha) * exact_nll[idx] - alpha * (nbr_sum / nbr_cnt.clamp_min(1.0))
            loss[idx] = torch.where(nbr_cnt > 0, smooth_nll, exact_nll[idx])

    if soft_targets.pos_range is not None and soft_targets.pos_width > 0 and soft_targets.pos_alpha > 0.0:
        p_start, p_end = soft_targets.pos_range
        w = int(soft_targets.pos_width)
        is_pos = valid & (flat_labels >= p_start) & (flat_labels < p_end)
        if is_pos.any():
            idx = is_pos.nonzero(as_tuple=False).squeeze(1)
            lbl = flat_labels[idx]
            rel = lbl - p_start
            gx = rel % w
            has_l = gx > 0
            has_r = (gx + 1 < w) & ((lbl + 1) < p_end)
            has_u = (lbl - w) >= p_start
            has_d = (lbl + w) < p_end
            nbr_sum = (
                torch.where(has_l, log_p[idx, (lbl - 1).clamp(p_start, p_end - 1)], 0.0)
                + torch.where(has_r, log_p[idx, (lbl + 1).clamp(p_start, p_end - 1)], 0.0)
                + torch.where(has_u, log_p[idx, (lbl - w).clamp(p_start, p_end - 1)], 0.0)
                + torch.where(has_d, log_p[idx, (lbl + w).clamp(p_start, p_end - 1)], 0.0)
            )
            nbr_cnt = (
                has_l.to(log_p.dtype) + has_r.to(log_p.dtype)
                + has_u.to(log_p.dtype) + has_d.to(log_p.dtype)
            )
            alpha = float(soft_targets.pos_alpha)
            smooth_nll = (1.0 - alpha) * exact_nll[idx] - alpha * (nbr_sum / nbr_cnt.clamp_min(1.0))
            loss[idx] = torch.where(nbr_cnt > 0, smooth_nll, exact_nll[idx])

    return torch.where(valid, loss, torch.zeros_like(loss))


def sft_step(
    model,
    optimizers,
    examples,
    pad,
    *,
    max_grad_norm=1.0,
    rhythm_weight=1.0,
    rhythm_token_range=None,
    soft_targets: SoftTargetSpec | None = None,
    microbatch_size=4,
):
    """Run one gradient-accumulated supervised teacher-forced step.

    Normalizes loss by total valid tokens (or total token weights) across the accumulated
    batch rather than averaging per-example means, so 1-token rest windows (``MAP_EOS``)
    cannot receive ~500x per-token gradient weight relative to densely mapped windows.
    Groups frozen-encoder examples by length into padded microbatches for ~2x faster GPU throughput.
    """
    if not examples:
        raise ValueError("No SFT examples provided")
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    opt_param_ids = {id(p) for opt in optimizers for group in opt.param_groups for p in group["params"]}
    groups = [[p for p in params if id(p) in opt_param_ids] for params in parameter_groups(model)]
    use_rhythm_weight = rhythm_weight != 1.0 and rhythm_token_range is not None
    total_tokens = sum(int(labels.ne(-100).sum().item()) for _, labels, _ in examples)
    if total_tokens == 0:
        raise ValueError("SFT examples contain no valid labels")
    if use_rhythm_weight:
        r_start, r_end = rhythm_token_range
        total_weight = 0.0
        for _, labels, _ in examples:
            valid = labels.ne(-100)
            rhythm = valid & (labels >= r_start) & (labels < r_end)
            total_weight += float(valid.sum().item()) + (float(rhythm_weight) - 1.0) * float(rhythm.sum().item())
        denom = max(1.0, total_weight)
    else:
        denom = float(total_tokens)

    def _compute_loss(logits, labels):
        flat_logits = logits.float().reshape(-1, logits.size(-1))
        flat_labels = labels.reshape(-1)
        if use_rhythm_weight:
            r_start, r_end = rhythm_token_range
            per_tok = _per_token_sft_nll(flat_logits, flat_labels, soft_targets=soft_targets)
            valid_mask = flat_labels.ne(-100)
            weights = torch.where(
                valid_mask & (flat_labels >= r_start) & (flat_labels < r_end),
                torch.full_like(per_tok, float(rhythm_weight)),
                valid_mask.to(per_tok.dtype),
            )
            return (per_tok * weights).sum() / denom
        if soft_targets is not None:
            return _per_token_sft_nll(flat_logits, flat_labels, soft_targets=soft_targets).sum() / denom
        return F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum") / denom

    mb = max(1, int(microbatch_size))
    can_batch = (
        mb > 1
        and len(examples) > 1
        and all("encoder_outputs" in cond and dec_in.size(0) == 1 for dec_in, _, cond in examples)
    )
    if can_batch:
        enc_shapes = {cond["encoder_outputs"].last_hidden_state.shape for _, _, cond in examples}
        can_batch = len(enc_shapes) == 1

    total_loss = 0.0
    if can_batch:
        ordered = sorted(examples, key=lambda ex: ex[0].size(1))
        for start in range(0, len(ordered), mb):
            chunk = ordered[start:start + mb]
            if len(chunk) == 1:
                dec_in, labels, cond = chunk[0]
                loss = _compute_loss(forward(model, dec_in, cond, pad).logits, labels)
            else:
                bsz = len(chunk)
                max_t = max(ex[0].size(1) for ex in chunk)
                device = chunk[0][0].device
                ids = torch.full((bsz, max_t), pad, device=device, dtype=chunk[0][0].dtype)
                lbls = torch.full((bsz, max_t), -100, device=device, dtype=chunk[0][1].dtype)
                mask = torch.zeros((bsz, max_t), device=device, dtype=torch.bool)
                hiddens = []
                for bi, (dec_in, labels, cond) in enumerate(chunk):
                    t_len = dec_in.size(1)
                    ids[bi, :t_len] = dec_in[0]
                    lbls[bi, :t_len] = labels[0]
                    mask[bi, :t_len] = dec_in[0].ne(pad)
                    hiddens.append(_apply_conditioning(model, cond))
                b_cond = {"encoder_outputs": BaseModelOutput(last_hidden_state=torch.cat(hiddens, dim=0))}
                logits = forward(model, ids, b_cond, pad, attention_mask=mask).logits
                loss = _compute_loss(logits, lbls)
            loss.backward()
            total_loss += loss.item()
    else:
        for decoder_input_ids, labels, conditions in examples:
            logits = forward(model, decoder_input_ids, conditions, pad).logits
            loss = _compute_loss(logits, labels)
            loss.backward()
            total_loss += loss.item()
    clipped = clip_grads(*groups, max_norm=max_grad_norm)
    for opt in optimizers:
        opt.step()
    return SftMetrics(loss=total_loss, tokens=total_tokens, **clipped, **conditioning_snapshot(model))


def conditioning_snapshot(model):
    """Current tanh(gate) values and projection norms of the fusion branches and diff_cond."""
    stats = {}
    fusion = getattr(model, "audio_fusion", None)
    if fusion is not None:
        stats.update(fusion.stats())
    diff_cond = getattr(model, "diff_cond", None)
    if diff_cond is not None:
        stats["diff_cond"] = diff_cond.stats()
    return {
        "gates": {name: values["gate"] for name, values in stats.items()},
        "proj_norms": {name: values["proj_norm"] for name, values in stats.items()},
    }


def autocast_ctx(device):
    """bf16 autocast on CUDA devices that support it, otherwise a no-op."""
    if torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _apply_conditioning(model, conditions):
    """Apply trainable audio_fusion and diff_cond to encoder hidden states once per window."""
    if "encoder_outputs" not in conditions:
        return None
    hidden = conditions["encoder_outputs"].last_hidden_state
    if "aux_features" in conditions and hasattr(model, "audio_fusion"):
        hidden = model.audio_fusion(hidden, conditions["aux_features"], active=conditions.get("active_aux"))
    use_diff_cond = conditions.get("active_diff_cond", True) and hasattr(model, "diff_cond")
    if use_diff_cond and conditions.get("diff_params") is not None:
        hidden = model.diff_cond(hidden, conditions["diff_params"])
    return hidden


def forward(model, ids, conditions, pad, *, use_cache=False, past_key_values=None, attention_mask=None):
    use_diff_cond = conditions.get("active_diff_cond", True) and hasattr(model, "diff_cond")
    if "encoder_outputs" in conditions:
        encoder_outputs = conditions["encoder_outputs"]
        hidden = _apply_conditioning(model, conditions)
        if hidden is not encoder_outputs.last_hidden_state:
            encoder_outputs = BaseModelOutput(last_hidden_state=hidden)
        model_cond = {"encoder_outputs": encoder_outputs}
    else:
        model_cond = {k: v for k, v in conditions.items() if k not in CONTROL_KEYS}
        if not use_diff_cond:
            model_cond.pop("diff_params", None)
    mask = ids.ne(pad) if attention_mask is None else attention_mask
    kwargs = dict(
        decoder_input_ids=ids,
        decoder_attention_mask=mask,
        use_cache=use_cache,
    )
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    with autocast_ctx(ids.device):
        return model(**model_cond, **kwargs)


class RefPolicySnapshot:
    """Lightweight CPU snapshot of trainable adapter/fusion weights for SFT-anchored GRPO KL."""

    def __init__(self, model, *, _named_entries=None):
        if _named_entries is not None:
            self._named_entries = _named_entries
            return
        lora_p, proj_p, gate_p = parameter_groups(model)
        tracked_ids = {id(p) for p in (*lora_p, *proj_p, *gate_p)}
        self._named_entries = [
            (name, p, p.detach().cpu().clone())
            for name, p in model.named_parameters()
            if id(p) in tracked_ids
        ]

    @contextmanager
    def active(self):
        saved = []
        with torch.no_grad():
            for _, param, ref_cpu in self._named_entries:
                saved.append(param.detach().clone())
                param.copy_(ref_cpu.to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for (_, param, _), cur in zip(self._named_entries, saved):
                    param.copy_(cur)

    def save(self, directory):
        """Persist the frozen KL reference weights atomically so resumes keep the original anchor."""
        payload = {
            "version": STATE_VERSION,
            "tensors": {name: ref_cpu for name, _, ref_cpu in self._named_entries},
        }
        atomic_write(Path(directory) / REF_ANCHOR_FILENAME, lambda temp: torch.save(payload, temp))

    @classmethod
    def load(cls, model, directory):
        """Load a saved KL anchor matching the model's trainable parameters, or None if absent/incompatible."""
        path = Path(directory) / REF_ANCHOR_FILENAME
        if not path.is_file():
            return None
        payload = torch.load(path, map_location="cpu", weights_only=False)
        tensors = payload.get("tensors") if isinstance(payload, dict) else None
        if not isinstance(tensors, dict):
            return None
        lora_p, proj_p, gate_p = parameter_groups(model)
        tracked_ids = {id(p) for p in (*lora_p, *proj_p, *gate_p)}
        named_entries = []
        for name, p in model.named_parameters():
            if id(p) not in tracked_ids:
                continue
            ref_cpu = tensors.get(name)
            if ref_cpu is None or tuple(ref_cpu.shape) != tuple(p.shape):
                return None
            named_entries.append((name, p, ref_cpu.detach().cpu().clone()))
        if not named_entries:
            return None
        return cls(model, _named_entries=named_entries)


def filter_top_p(logits, top_p):
    """Mask logits outside the smallest set of tokens whose probability mass reaches top_p."""
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    remove = sorted_logits.softmax(dim=-1).cumsum(dim=-1) > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    filtered = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, filtered)


_grpo_graph_cache = {}
_grpo_graph_unsupported = False


class _AutocastGraphDecoder(CUDAGraphDecoder):
    """CUDAGraphDecoder captured under bf16 autocast so live FP32 LoRA updates replay cleanly."""

    def capture(self, cache):
        with torch.no_grad(), autocast_ctx(self.model.device):
            super().capture(cache)


def clear_grpo_graph_cache(model=None):
    """Release cached GRPO CUDA graphs (e.g. when unwrapping or swapping models)."""
    if model is None:
        _grpo_graph_cache.clear()
        return
    mid = id(model)
    for key in [k for k in _grpo_graph_cache if k[0] == mid]:
        del _grpo_graph_cache[key]


def _disable_grpo_graph(error):
    """Switch sampling to the eager path for the rest of the process, and say so."""
    global _grpo_graph_unsupported
    _grpo_graph_unsupported = True
    clear_grpo_graph_cache()
    print(
        f"WARNING: CUDA-graph GRPO sampling failed ({type(error).__name__}: {error}); "
        "using the much slower eager sampler for the rest of this run.",
        flush=True,
    )


def _can_use_grpo_graph(model, prefix, conditions, tokenizer) -> bool:
    return (
        not _grpo_graph_unsupported
        and prefix.device.type == "cuda"
        and "encoder_outputs" in conditions
        and hasattr(model, "prepare_inputs_for_generation")
        and not prefix.eq(tokenizer.pad_id).any().item()
    )


def _is_adapter_active(model) -> bool:
    for m in model.modules():
        if hasattr(m, "disable_adapters"):
            return not bool(m.disable_adapters)
    return False


def _get_grpo_graph_decoder(model, batch_size, enc_shape, hidden_dtype, need_len):
    model_max = getattr(model.config, "max_target_positions", 2048)
    if need_len > model_max:
        return None
    # Single 1024-token bucket covers almost all GRPO windows (avoids multi-bucket graph churn).
    cache_len = 1024 if need_len <= 1024 else min(model_max, 2048 if need_len <= 2048 else model_max)
    key = (id(model), _is_adapter_active(model), batch_size, cache_len, enc_shape, hidden_dtype)
    if key not in _grpo_graph_cache:
        kv_cache = get_cache(model, batch_size, 1, 1.0, max_cache_len=cache_len)
        decoder = _AutocastGraphDecoder(model, batch_size, enc_shape, hidden_dtype)
        # Eagerly allocate any lazy StaticCache buffers on the default stream before graph capture.
        with torch.no_grad(), autocast_ctx(model.device):
            _ = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=decoder.static_enc_hidden),
                decoder_input_ids=decoder.static_token,
                past_key_values=kv_cache,
                cache_position=decoder.static_cache_pos,
                use_cache=True,
            )
        torch.cuda.synchronize()
        decoder.capture(kv_cache)
        _grpo_graph_cache[key] = (decoder, kv_cache)
    return _grpo_graph_cache[key]


@torch.no_grad()
def sample(
    model,
    prefix,
    conditions,
    tokenizer,
    count,
    length,
    generator=None,
    *,
    temperature=0.9,
    top_p=0.9,
    monotonic_time=True,
):
    """Sample `count` MAP continuations of up to `length` tokens (matching inference sampling & monotonic time)."""
    device = prefix.device
    p_len = prefix.size(1)

    # Enforce monotonic TIME_SHIFT tokens (matching MonotonicTimeShiftLogitsProcessor at inference).
    event_start = getattr(tokenizer, "event_start", None)
    event_end = getattr(tokenizer, "event_end", None)
    use_mono = bool(monotonic_time and event_start and event_end and E.TIME_SHIFT in event_start)
    if use_mono:
        ts_start = int(event_start[E.TIME_SHIFT])
        ts_end = int(event_end[E.TIME_SHIFT])
        sos_list = [int(v) for v in getattr(tokenizer, "context_sos", {}).values()]
        if hasattr(tokenizer, "sos_id"):
            sos_list.append(int(tokenizer.sos_id))
        sos_set = set(sos_list)
        init_ts = -1
        for tok in prefix[0].tolist():
            if tok in sos_set:
                init_ts = -1
            elif ts_start <= tok < ts_end:
                init_ts = tok
        initial_ts = torch.full((count,), init_ts, device=device, dtype=torch.long)
        last_ts = initial_ts
        ts_vocab = torch.arange(ts_start, ts_end, device=device, dtype=torch.long)

    def _pick_token(logits):
        nonlocal last_ts
        if use_mono:
            active_mask = last_ts > ts_start
            if active_mask.any():
                invalid_ts = (ts_vocab.unsqueeze(0) < last_ts.unsqueeze(1)) & active_mask.unsqueeze(1)
                logits = logits.clone()
                logits[:, ts_start:ts_end] = logits[:, ts_start:ts_end].masked_fill(invalid_ts, float("-inf"))
        if temperature != 1.0:
            logits = logits / temperature
        logits = filter_top_p(logits, top_p)
        token = torch.multinomial(logits.softmax(-1), 1, generator=generator)
        if use_mono:
            tok_flat = token[:, 0]
            is_ts = (tok_flat >= ts_start) & (tok_flat < ts_end)
            last_ts = torch.where(is_ts, tok_flat, last_ts)
        return token

    # Fast CUDA-graph decode path (~5x faster than eager HF wrapper, reads live LoRA weights in-place).
    if _can_use_grpo_graph(model, prefix, conditions, tokenizer):
        try:
            with autocast_ctx(device):
                hidden = _apply_conditioning(model, conditions)
            enc_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else hidden.dtype
            hidden = hidden.to(enc_dtype)
            enc_shape = (count, hidden.size(1), hidden.size(2))
            entry = _get_grpo_graph_decoder(model, count, enc_shape, enc_dtype, p_len + length)
            if entry is not None:
                decoder, kv_cache = entry
                _reset_cache(kv_cache)
                decoder.set_encoder_hidden(hidden.expand(count, -1, -1))
                cache_pos = torch.arange(p_len, device=device, dtype=torch.long)
                with autocast_ctx(device):
                    prefill_out = model(
                        encoder_outputs=BaseModelOutput(last_hidden_state=decoder.static_enc_hidden),
                        decoder_input_ids=prefix.expand(count, -1),
                        past_key_values=kv_cache,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                out_tokens = torch.empty((count, length), device=device, dtype=torch.long)
                done = torch.zeros(count, device=device, dtype=torch.bool)
                lengths = torch.zeros(count, device=device, dtype=torch.long)
                step_pos = torch.tensor([p_len], device=device, dtype=torch.long)
                logits = prefill_out.logits[:, -1].float()
                for step in range(length):
                    token = _pick_token(logits)
                    out_tokens[:, step] = token[:, 0]
                    lengths += ~done
                    done |= token[:, 0].eq(tokenizer.eos_id) | token[:, 0].eq(tokenizer.context_eos[ContextType.MAP])
                    if done.all() or step + 1 >= length:
                        break
                    logits = decoder.replay(token, step_pos)
                    step_pos.add_(1)
                return [out_tokens[i, :n] for i, n in enumerate(lengths.tolist())]
        except Exception as error:
            _disable_grpo_graph(error)
            if use_mono:
                last_ts = initial_ts  # drop the monotonic state of the abandoned attempt

    # Eager fallback (CPU, padded prefixes, or unsupported backends).
    ids = prefix.expand(count, -1)
    done = torch.zeros(count, device=device, dtype=torch.bool)
    lengths = torch.zeros_like(done, dtype=torch.long)
    past = None
    enc_cond = conditions
    for step in range(length):
        if step == 0:
            out = forward(model, prefix, enc_cond, tokenizer.pad_id, use_cache=False)
            hidden = out.encoder_last_hidden_state.expand(count, -1, -1)
            enc_cond = {"encoder_outputs": BaseModelOutput(last_hidden_state=hidden)}
            logits = out.logits[:, -1].float().expand(count, -1).clone()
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
        token = _pick_token(logits)
        ids = torch.cat((ids, token), dim=1)
        lengths += ~done
        done |= token[:, 0].eq(tokenizer.eos_id) | token[:, 0].eq(tokenizer.context_eos[ContextType.MAP])
        if done.all():
            break
    return [row[p_len:p_len + n] for row, n in zip(ids, lengths.tolist())]


def log_probs(model, prefix, conditions, actions, pad):
    """Per-position log-softmax over the vocabulary for teacher-forced `actions` after `prefix`."""
    ids = torch.cat((prefix, actions[None, :-1]), dim=1)
    logits = forward(model, ids, conditions, pad).logits[0, -len(actions):]
    return logits.float().log_softmax(-1)


def batched_log_probs(model, prefix, conditions, group, pad):
    """Batched teacher-forced log-softmax for all `G` rollouts sharing `prefix` and `conditions`.

    Returns ``(log_probs_padded, lengths)`` where ``log_probs_padded`` has shape ``(G, max_len, V)``
    and each row ``i`` is valid on ``[:lengths[i]]``.
    """
    G = len(group)
    lengths = [len(a) for a in group]
    max_len = max(lengths)
    p_len = prefix.size(1)
    device = prefix.device
    ids = torch.full((G, p_len + max_len - 1), pad, device=device, dtype=prefix.dtype)
    ids[:, :p_len] = prefix
    mask = torch.zeros((G, p_len + max_len - 1), device=device, dtype=torch.bool)
    mask[:, :p_len] = prefix.ne(pad)
    for i, a in enumerate(group):
        L = lengths[i]
        if L > 1:
            ids[i, p_len:p_len + L - 1] = a[:-1]
            mask[i, p_len:p_len + L - 1] = True
    if "encoder_outputs" in conditions:
        hidden = _apply_conditioning(model, conditions)
        b_cond = {"encoder_outputs": BaseModelOutput(last_hidden_state=hidden.expand(G, -1, -1))}
    else:
        b_cond = {
            k: (v.expand(G, *([-1] * (v.ndim - 1))) if isinstance(v, torch.Tensor) and v.size(0) == 1 else v)
            for k, v in conditions.items()
        }
    logits = forward(model, ids, b_cond, pad, attention_mask=mask).logits[:, p_len - 1:]
    return logits.float().log_softmax(-1), lengths


def token_kl(policy, ref):
    """Exact per-state KL(policy || ref) from log-probabilities."""
    return (policy.exp() * (policy - ref)).sum(-1)


def update(
    model,
    optimizer,
    prefix,
    conditions,
    group,
    rewards,
    pad,
    beta,
    epochs,
    *,
    ref_snapshot=None,
    min_std=0.02,
    std_floor=0.05,
):
    """Clipped GRPO with exact per-state KL to either a frozen SFT snapshot or stock V32."""
    scores = torch.tensor(rewards, device=prefix.device, dtype=torch.float32)
    std = scores.std(unbiased=False)
    if float(std.item()) < float(min_std):
        return UpdateMetrics(updated=False, **conditioning_snapshot(model))
    advantages = (scores - scores.mean()) / std.clamp_min(float(std_floor))
    if not advantages.any():
        return UpdateMetrics(updated=False, **conditioning_snapshot(model))
    G = len(group)
    reference = base_conditions(conditions)
    # Compute reference log-probs once per group in a single batched pass (frozen across GRPO epochs).
    if ref_snapshot is not None:
        with torch.no_grad(), ref_snapshot.active():
            ref_lps, lengths = batched_log_probs(model, prefix, conditions, group, pad)
    else:
        with torch.no_grad(), model.disable_adapter():
            ref_lps, lengths = batched_log_probs(model, prefix, reference, group, pad)
    ref_lps = ref_lps.detach()

    max_len = ref_lps.size(1)
    actions_pad = torch.zeros((G, max_len), device=prefix.device, dtype=torch.long)
    valid_mask = torch.zeros((G, max_len), device=prefix.device, dtype=torch.bool)
    for i, a in enumerate(group):
        L = lengths[i]
        actions_pad[i, :L] = a
        valid_mask[i, :L] = True
    len_denom = valid_mask.sum(dim=1).clamp_min(1).float()  # (G,)

    groups = parameter_groups(model)
    old_selected = None
    losses = []
    kls = []
    grads = []
    clipped = 0
    tokens = 0
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        policy_lps, _ = batched_log_probs(model, prefix, conditions, group, pad)
        selected = policy_lps.gather(2, actions_pad.unsqueeze(-1)).squeeze(-1)  # (G, max_len)
        if old_selected is None:
            old_selected = selected.detach()
        ratio = (selected - old_selected).exp()
        clipped += (((ratio < .8) | (ratio > 1.2)) & valid_mask).sum().item()
        tokens += int(valid_mask.sum().item())
        adv = advantages[:, None]
        objective = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
        kl = token_kl(policy_lps, ref_lps)  # (G, max_len)
        per_tok_loss = (beta * kl - objective) * valid_mask
        # Mean per rollout, then mean across group (matches exact sequential per-rollout normalization).
        loss = (per_tok_loss.sum(dim=1) / len_denom).mean()
        loss.backward()
        grads.append(clip_grads(*groups, max_norm=1.0))
        optimizer.step()
        losses.append(float(loss.item()))
        kls.append(float(((kl * valid_mask).sum(dim=1) / len_denom).mean().item()))
    return UpdateMetrics(
        updated=True,
        loss=mean(losses),
        kl=mean(kls),
        clip_frac=clipped / max(1, tokens),
        **{key: mean(g[key] for g in grads) for key in grads[0]},
        **conditioning_snapshot(model),
    )


def save_training_state(
    directory,
    *,
    optimizer,
    groups,
    updates,
    seed,
    aux,
    generator=None,
    best_grpo_reward=None,
    best_sft_nll=None,
):
    """Persist optimizer and GRPO progress atomically alongside the adapter."""
    payload = {
        "version": STATE_VERSION,
        "groups": int(groups),
        "updates": int(updates),
        "seed": seed,
        "aux": list(aux),
        "optimizer": optimizer.state_dict(),
        "generator_state": generator.get_state().cpu() if generator is not None else None,
        "best_grpo_reward": best_grpo_reward,
        "best_sft_nll": best_sft_nll,
    }
    atomic_write(Path(directory) / STATE_FILENAME, lambda temp: torch.save(payload, temp))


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
    temperature=0.9,
    top_p=0.9,
):
    """Evaluate teacher-forced NLL, KL, and sampled rewards on fixed held-out windows."""
    if not windows:
        raise ValueError("No evaluation windows provided")
    totals = {k: [] for k in REWARD_KEYS}
    nlls = []
    kls = []
    rel_rms = {}
    adapter_ctx = model.disable_adapter if hasattr(model, "disable_adapter") else nullcontext
    fusion = getattr(model, "audio_fusion", None)
    diff_cond = getattr(model, "diff_cond", None)
    for idx, (prefix, conditions, target, reference) in enumerate(windows):
        device = prefix.device
        target_ids = torch.tensor(target, device=device, dtype=torch.long)
        base_cond = base_conditions(conditions)
        diff_params = conditions.get("diff_params")
        target_sr = conditions.get("target_sr")
        if target_sr is None:
            target_sr = target_sr_of(conditions)
        ref_metrics = compute_window_metrics(reference, diff_params=diff_params)
        if disable_adapter:
            eval_cond = base_cond
            with adapter_ctx():
                policy_lp = log_probs(model, prefix, eval_cond, target_ids, tokenizer.pad_id)
                if collect_ref_log_probs is not None:
                    collect_ref_log_probs.append(policy_lp.detach())
                gen = torch.Generator(device=device).manual_seed(seed + idx)
                draws = sample(
                    model, prefix, eval_cond, tokenizer, samples_per_window, len(target), gen,
                    temperature=temperature, top_p=top_p,
                )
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
            kl = token_kl(policy_lp, ref_lp).mean().item()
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
            draws = sample(
                model, prefix, eval_cond, tokenizer, samples_per_window, len(target), gen,
                temperature=temperature, top_p=top_p,
            )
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
                truncated=is_truncated(actions, tokenizer, len(target)),
            )
            for key, value in breakdown.items():
                totals[key].append(value)
    renamed = {"total": "reward", "valid": "valid_rate"}
    return {
        "windows": len(windows),
        "samples": len(totals["total"]),
        **{renamed.get(key, key): mean(values) for key, values in totals.items()},
        "nll": mean(nlls),
        "kl": mean(kls),
        "relative_rms": {name: mean(vals) for name, vals in rel_rms.items()},
    }


def _ablation_modes(model):
    """(label, active aux encoders, use diff_cond) for each post-hoc ablation of a fused adapter."""
    fusion = getattr(model, "audio_fusion", None)
    diff_cond = getattr(model, "diff_cond", None)
    if fusion is None and diff_cond is None:
        return []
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
    return modes


@torch.no_grad()
def evaluate_against_base(
    model,
    windows,
    tokenizer,
    data_args,
    *,
    samples_per_window=2,
    seed=0,
    ablate=False,
    temperature=0.9,
    top_p=0.9,
    base_cache=None,
):
    """Evaluate stock V32 and the adapter on held-out windows, optionally with every post-hoc ablation.

    Pass a mutable dict as ``base_cache`` to evaluate stock V32 once and reuse its metrics and
    reference log-probs across repeated mid-run evaluations.
    """
    kwargs = dict(samples_per_window=samples_per_window, seed=seed, temperature=temperature, top_p=top_p)
    if base_cache is not None and "base" in base_cache and "ref_log_probs" in base_cache:
        ref_cache = base_cache["ref_log_probs"]
        results = {"base": dict(base_cache["base"])}
    else:
        ref_cache = []
        base_entry = evaluate_windows(
            model, windows, tokenizer, data_args, disable_adapter=True,
            collect_ref_log_probs=ref_cache, **kwargs,
        )
        results = {"base": dict(base_entry)}
        if base_cache is not None:
            base_cache["base"] = dict(base_entry)
            base_cache["ref_log_probs"] = ref_cache
    modes = _ablation_modes(model) if ablate else []
    if not modes and hasattr(model, "disable_adapter"):
        # Every adapter component active.
        modes = [("full" if (getattr(model, "audio_fusion", None) is not None or getattr(model, "diff_cond", None) is not None) else "policy", None, True)]
    for label, active, use_dc in modes:
        results[label] = evaluate_windows(model, windows, tokenizer, data_args, disable_adapter=False,
                                          active_aux=active, active_diff_cond=use_dc,
                                          ref_log_probs=ref_cache, **kwargs)
    base_reward = results["base"]["reward"]
    base_nll = results["base"]["nll"]
    for label, entry in results.items():
        entry["reward_delta"] = 0.0 if label == "base" else entry["reward"] - base_reward
        entry["nll_delta"] = 0.0 if label == "base" else entry["nll"] - base_nll
    return results


@torch.no_grad()
def evaluate_ablation(model, windows, tokenizer, data_args, *, samples_per_window=2, seed=0):
    """Evaluate stock V32 and post-hoc LoRA / auxiliary encoder / diff_cond ablations on held-out windows."""
    return evaluate_against_base(model, windows, tokenizer, data_args,
                                 samples_per_window=samples_per_window, seed=seed, ablate=True)


def format_eval_table(results):
    """Render evaluation / ablation metrics as a compact fixed-width table."""
    header = (
        f"{'mode':<20} {'reward':>8} {'d_rew':>8} {'timing':>7} {'dens':>6} "
        f"{'flow':>6} {'rhy':>6} {'ov<1R':>6} {'sr':>6} {'pp':>6} {'|dSR|':>6} {'valid':>6} {'nll':>7} {'d_nll':>8} {'kl':>8}"
    )
    lines = [header, "-" * len(header)]
    for label, entry in results.items():
        d_rew = entry.get("reward_delta", 0.0)
        d_nll = entry.get("nll_delta", 0.0)
        lines.append(
            f"{label:<20} {entry['reward']:>8.4f} {d_rew:>+8.4f} {entry['timing']:>7.4f} "
            f"{entry['density']:>6.4f} {entry['flow']:>6.4f} {entry.get('rhythm', 0.0):>6.4f} "
            f"{entry.get('stack_rate', 0.0) * 100:>5.1f}% {entry.get('sr', 0.0):>6.4f} "
            f"{entry.get('pp', 0.0):>6.4f} {entry.get('sr_abs_err', 0.0):>6.3f} "
            f"{entry['valid_rate'] * 100:>5.1f}% {entry['nll']:>7.4f} {d_nll:>+8.4f} {entry['kl']:>8.5f}"
        )
    return "\n".join(lines)
