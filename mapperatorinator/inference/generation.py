"""In-process generation: logits processors, EOS ids, encoder precompute and HF generate(), plus token stats.

Used directly by the processor and by the inference server process; compiled_decode.py is the CUDA-graph fast path."""
import time
import torch

from transformers import LogitsProcessor, LogitsProcessorList, ClassifierFreeGuidanceLogitsProcessor, TemperatureLogitsWarper
from transformers.modeling_outputs import BaseModelOutput

from mapperatorinator.event import EventType, ContextType, MILISECONDS_PER_STEP
from mapperatorinator.inference.logit_processors import TimeshiftBias, LookbackBiasLogitsWarper, \
    MonotonicTimeShiftLogitsProcessor
from mapperatorinator.inference.cache_utils import get_cache


def _prompt_token_counts(model_kwargs, pad_token_id: int | None) -> torch.Tensor | None:
    decoder_attention_mask = model_kwargs.get("decoder_attention_mask")
    if isinstance(decoder_attention_mask, torch.Tensor):
        return decoder_attention_mask.to(torch.long).sum(dim=-1).cpu()

    decoder_input_ids = model_kwargs.get("decoder_input_ids")
    if not isinstance(decoder_input_ids, torch.Tensor):
        return None

    if pad_token_id is None:
        return torch.full((decoder_input_ids.shape[0],), decoder_input_ids.shape[1], dtype=torch.long)

    return decoder_input_ids.ne(pad_token_id).to(torch.long).sum(dim=-1).cpu()


def _output_token_counts(result: torch.Tensor, pad_token_id: int | None) -> torch.Tensor:
    if pad_token_id is None:
        return torch.full((result.shape[0],), result.shape[1], dtype=torch.long)

    return result.ne(pad_token_id).to(torch.long).sum(dim=-1)


def _build_generation_stats(
        result: torch.Tensor,
        model_kwargs: dict,
        pad_token_id: int | None,
        elapsed_seconds: float,
) -> dict:
    prompt_token_counts = _prompt_token_counts(model_kwargs, pad_token_id)
    generated_token_counts = _output_token_counts(result, pad_token_id)
    if prompt_token_counts is not None:
        generated_token_counts = torch.clamp(generated_token_counts - prompt_token_counts, min=0)

    generated_tokens = int(generated_token_counts.sum().item())
    tokens_per_second = generated_tokens / elapsed_seconds if elapsed_seconds > 0 else 0.0

    return {
        "generated_tokens": generated_tokens,
        "generated_tokens_per_sample": generated_token_counts.tolist(),
        "elapsed_seconds": float(elapsed_seconds),
        "tokens_per_second": tokens_per_second,
    }


def get_eos_token_id(tokenizer, lookback_time: float = 0, lookahead_time: float = 0, context_type: ContextType = None):
    eos_token_id = [tokenizer.eos_id]
    if context_type is not None and context_type in tokenizer.context_eos:
        eos_token_id.append(tokenizer.context_eos[context_type])
    if lookback_time > 0:
        eos_token_id.extend(range(tokenizer.event_start[EventType.TIME_SHIFT], tokenizer.event_start[EventType.TIME_SHIFT] + int(lookback_time / MILISECONDS_PER_STEP)))
    if lookahead_time > 0:
        eos_token_id.extend(range(tokenizer.event_end[EventType.TIME_SHIFT] - int(lookahead_time / MILISECONDS_PER_STEP), tokenizer.event_end[EventType.TIME_SHIFT]))
    return eos_token_id


def build_logits_processors(tokenizer, cfg_scale, timeshift_bias, temperature, lookback_time):
    """Create the logits processors used by every generate path."""
    logits_processor_list = LogitsProcessorList()
    if cfg_scale > 1.0:
        logits_processor_list.append(ClassifierFreeGuidanceLogitsProcessor(cfg_scale))

    logits_processor_list.append(MonotonicTimeShiftLogitsProcessor(tokenizer))

    if timeshift_bias != 0:
        logits_processor_list.append(
            TimeshiftBias(
                timeshift_bias,
                tokenizer.event_start[EventType.TIME_SHIFT],
                tokenizer.event_end[EventType.TIME_SHIFT]
            )
        )
    logits_processor_list.append(TemperatureLogitsWarper(temperature))
    if lookback_time > 0:
        logits_processor_list.append(LookbackBiasLogitsWarper(lookback_time, tokenizer))
    return logits_processor_list


@torch.no_grad()
def precompute_encoder_outputs(
    model,
    frames: torch.Tensor,
    diff_params: torch.Tensor | None = None,
    batch_size: int = 16,
    *,
    audio_path: str | None = None,
    frame_times_ms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the encoder (mel + transformer encoder + optional fusion/difficulty conditioning) for all windows.

    The encoder is a pure function of the audio window + static conditioning, so
    computing all windows in large batches before the sequential decode loop is
    much cheaper than one window at a time inside it.

    Args:
        model: Mapperatorinator
        frames: (N, L_raw) raw audio windows, fp32
        diff_params: difficulty-conditioner parameters, a single row (broadcast) or one row per window
        batch_size: chunk size for the encoder forward
        audio_path: optional path to the original stereo audio file for song-level auxiliary encoders
        frame_times_ms: optional (N,) window start timestamps in milliseconds

    Returns: (N, L_enc, D) tensor of encoder hidden states in input order, on
             CPU so long songs don't pin the whole song's encoder state in VRAM
             (a one-hour song is thousands of windows / several GB). Callers
             move one window at a time back to the device, which is negligible
             (~1.5 MB per window) next to the decode cost.
    """
    n = frames.shape[0]
    device = model.device
    encoder = model.get_encoder()
    chunks = []
    model.eval()

    # NOTE on determinism: batched matmuls/attention use different GPU kernels
    # than single-row, so the encoder output is NOT bit-identical to the
    # original one-window-at-a-time path. This propagates into sampling
    # divergence, so output is quality-equivalent but not byte-identical
    # (greedy still matches closely; only sampled runs diverge). Comparable to
    # bf16-vs-fp32 drift.
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        dp = None
        if diff_params is not None:
            dp = diff_params.to(device)
            # A single parameter row is broadcast across the batch by the conditioner.
            if dp.ndim > 1 and dp.shape[0] > 1:
                dp = dp[start:end]
        enc_kwargs = {"diff_params": dp, "return_dict": True}
        if audio_path is not None and frame_times_ms is not None:
            enc_kwargs["audio_paths"] = [audio_path] * (end - start)
            enc_kwargs["window_starts_ms"] = frame_times_ms[start:end]
        hidden = encoder(frames[start:end].to(device), **enc_kwargs).last_hidden_state
        chunks.append(hidden.cpu())  # (b, L_enc, D)

    return torch.cat(chunks, dim=0)


@torch.no_grad()
def model_precompute_encoder(model, model_kwargs, *, audio_path: str | None = None):
    """Server-side handler for the precompute-encoder op. Returns ((N, L_enc, D)
    CPU tensor, stats)."""
    if audio_path is None:
        audio_path = model_kwargs.pop("audio_path", None)
    frame_times_ms = model_kwargs.pop("frame_times_ms", None)
    model_kwargs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in model_kwargs.items()}
    frames = model_kwargs['inputs']

    start_time = time.perf_counter()
    hidden = precompute_encoder_outputs(
        model,
        frames,
        model_kwargs.get("diff_params"),
        batch_size=frames.shape[0],
        audio_path=audio_path,
        frame_times_ms=frame_times_ms,
    )  # returned on CPU
    elapsed_seconds = time.perf_counter() - start_time

    stats = {
        "generated_tokens": 0,
        "generated_tokens_per_sample": [0] * hidden.shape[0],
        "elapsed_seconds": float(elapsed_seconds),
        "tokens_per_second": 0.0,
    }
    return hidden, stats


class _PlayabilityHFLogitsProcessor(LogitsProcessor):
    """Adapter running PlayabilityGuardrail inside HF model.generate()."""

    def __init__(self, guardrail):
        self.guardrail = guardrail
        self._initialized = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self._initialized:
            self.guardrail.init_from_prompt(input_ids)
            self._initialized = True
        else:
            self.guardrail.update(input_ids[:, -1:])
        out = scores.clone()
        return self.guardrail.apply(out)


@torch.no_grad()
def model_generate(model, tokenizer, model_kwargs, generate_kwargs):
    # To device
    model_kwargs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in model_kwargs.items()}
    model_kwargs = {k: v.to(model.dtype) if k != "inputs" and isinstance(v, torch.Tensor) and v.dtype == torch.float32 else v for k, v in model_kwargs.items()}

    # Precomputed encoder hidden states (see precompute_encoder_outputs) replace
    # the raw audio: model.generate skips the encoder prefill entirely.
    encoder_hidden = model_kwargs.pop('encoder_outputs', None)
    if encoder_hidden is not None:
        model_kwargs.pop('inputs', None)
        batch_size = encoder_hidden.shape[0]
        model_kwargs['encoder_outputs'] = BaseModelOutput(last_hidden_state=encoder_hidden)
    else:
        batch_size = model_kwargs['inputs'].shape[0]
    # print(f"[Model Generate] Batch size: {batch_size}, Model device: {model.device}")

    precision = generate_kwargs.pop('precision', 'fp32')
    cfg_scale = generate_kwargs.pop('cfg_scale', 1.0)
    timeshift_bias = generate_kwargs.pop('timeshift_bias', 0)
    temperature = generate_kwargs.pop('temperature', 1.0)
    lookback_time = generate_kwargs.pop('lookback_time', 0.0)
    lookahead_time = generate_kwargs.pop('lookahead_time', 0.0)
    context_type = generate_kwargs.pop('context_type', None)
    playability_guardrail = generate_kwargs.pop('playability_guardrail', None)
    if context_type is not None:
        context_type = ContextType(context_type)  # Convert to ContextType enum

    # Create the logits processors
    logits_processor_list = build_logits_processors(tokenizer, cfg_scale, timeshift_bias, temperature, lookback_time)
    if playability_guardrail is not None:
        logits_processor_list.append(_PlayabilityHFLogitsProcessor(playability_guardrail))

    # Prepare cache
    cache = get_cache(model, batch_size, generate_kwargs.get('num_beams', 1), cfg_scale)
    pad_token_id = generate_kwargs.get('pad_token_id', getattr(tokenizer, 'pad_id', None))

    # Perform batched generation
    with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=precision == 'amp'):
        start_time = time.perf_counter()
        result = model.generate(
            **model_kwargs,
            **generate_kwargs,
            use_cache=True,
            past_key_values=cache,
            logits_processor=logits_processor_list,
            eos_token_id=get_eos_token_id(tokenizer, lookback_time=lookback_time, lookahead_time=lookahead_time, context_type=context_type),
        )
        elapsed_seconds = time.perf_counter() - start_time

    result = result.cpu()
    stats = _build_generation_stats(result, model_kwargs, pad_token_id, elapsed_seconds)

    return result, stats


@torch.no_grad()
def model_forward(model, model_kwargs, generate_kwargs):
    # To device
    model_kwargs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in model_kwargs.items()}
    model_kwargs = {k: v.to(model.dtype) if k != "inputs" and isinstance(v, torch.Tensor) and v.dtype == torch.float32 else v for k, v in model_kwargs.items()}
    model_kwargs["frames"] = model_kwargs.pop('inputs', None)  # Rename for compatibility
    precision = generate_kwargs.pop('precision', 'fp32')
    cfg_scale = generate_kwargs.pop('cfg_scale', 1.0)

    # Prepare inputs for the model
    model_kwargs = model.prepare_inputs_for_generation(**model_kwargs)

    # Create the logits processors
    logits_processor_list = LogitsProcessorList()
    if cfg_scale > 1.0:
        logits_processor_list.append(ClassifierFreeGuidanceLogitsProcessor(cfg_scale))

    # Perform forward pass
    with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=precision == 'amp'):
        logits = model.forward(**model_kwargs).logits.to(torch.float32)

    logits = logits_processor_list(model_kwargs["decoder_input_ids"], logits).cpu()
    return logits
