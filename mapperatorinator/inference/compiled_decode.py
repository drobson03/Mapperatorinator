"""Custom decode loop for osuT5 using direct CUDA graph capture.

model.generate() rebuilds tensors and runs host-syncing logits processors every
step, which leaves this small decoder GPU-underutilised. This module replaces it
with a tight loop:
  1. prefill  — eager, processes the prompt, fills the StaticCache
  2. decode   — the single-token forward is captured into a CUDA graph and
                replayed per token. prepare_inputs runs on CPU between replays
                (cheap), logits processors + top-p sampling run in Python.

The decode graph is shape-static (batch, 1 token) and is captured ONCE then
reused across all windows. The encoder hidden state is a static buffer rewritten
per window; the StaticCache is reset (not reallocated) per window.

Output is quality-equivalent (not bit-identical) to HF generate: the sampling RNG
draw order differs, and the batched encoder precompute perturbs the encoder
hidden states at the last bit, so sampled tokens can diverge. Greedy decoding
matches HF token-for-token.
"""
import time
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput
from transformers import LogitsProcessorList

from mapperatorinator.inference.cache_utils import get_cache
from mapperatorinator.inference.generation import get_eos_token_id, _build_generation_stats, build_logits_processors, model_generate
from mapperatorinator.event import ContextType, EventType
from mapperatorinator.inference.logit_processors import (
    LookbackBiasLogitsWarper,
    MonotonicTimeShiftLogitsProcessor,
)
from transformers import TemperatureLogitsWarper


class CaptureError(RuntimeError):
    """CUDA graph capture failed (unsupported GPU/backend or model architecture)."""


class _IncrementalMonotonicMask:
    """O(1)-per-step replacement for MonotonicTimeShiftLogitsProcessor.

    The stock processor re-scans the whole growing sequence every token (O(T^2)
    per window) to find the last TIME_SHIFT and whether it came after the last
    SOS. We track that as running per-row state instead: the mask forbids any
    time-shift token strictly smaller than the last emitted one (time can't go
    backwards), active only while a time-shift is the most recent structural
    event. Produces bit-identical masks to the stock processor (greedy-verified).
    """

    def __init__(self, tokenizer, device):
        self.ts_start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.ts_end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.sos_ids = torch.tensor(
            [tokenizer.sos_id] + list(getattr(tokenizer, "context_sos", {}).values()),
            dtype=torch.long, device=device)
        self.ts_vocab = torch.arange(self.ts_start, self.ts_end, device=device)
        self.last_ts_value = None  # (batch,) long
        self.active = None         # (batch,) bool

    def init_from_prompt(self, input_ids):
        device = input_ids.device
        b, L = input_ids.shape
        is_ts = (input_ids >= self.ts_start) & (input_ids < self.ts_end)
        is_sos = torch.isin(input_ids, self.sos_ids)
        idx = torch.arange(L, device=device).expand(b, -1)
        last_ts_idx = torch.max(torch.where(is_ts, idx, -1), dim=1).values
        last_sos_idx = torch.max(torch.where(is_sos, idx, -1), dim=1).values
        rows = torch.arange(b, device=device)
        self.last_ts_value = torch.where(
            last_ts_idx != -1,
            input_ids[rows, last_ts_idx.clamp(min=0)] - self.ts_start,
            torch.zeros(b, dtype=torch.long, device=device))
        self.active = (last_ts_idx != -1) & (last_ts_idx > last_sos_idx)
        return self

    def apply(self, scores):
        # Forbid time-shift *tokens* below the last emitted one, for active rows.
        # ts_vocab holds token ids, so the threshold is ts_start + last value (the
        # id of the last time-shift), matching the stock processor exactly.
        thresh = (self.ts_start + self.last_ts_value).unsqueeze(1)
        invalid = (self.ts_vocab.unsqueeze(0) < thresh) & self.active.unsqueeze(1)
        scores[:, self.ts_start:self.ts_end].masked_fill_(invalid, -float('inf'))
        return scores

    def update(self, tok):
        t = tok.reshape(-1)
        is_ts = (t >= self.ts_start) & (t < self.ts_end)
        is_sos = torch.isin(t, self.sos_ids)
        self.last_ts_value = torch.where(is_ts, t - self.ts_start, self.last_ts_value)
        self.active = torch.where(is_ts, torch.ones_like(self.active),
                                  torch.where(is_sos, torch.zeros_like(self.active), self.active))


class CUDAGraphDecoder:
    """Captures a fixed-shape single-token decode step into a CUDA graph.

    All inputs are static buffers; callers write new values then replay.
    The encoder hidden state and cache are also static (rewritten/reset externally).
    Captured once, reused across windows.
    """

    def __init__(self, model, batch_size, enc_shape, dtype):
        self.model = model
        self.batch_size = batch_size
        device = model.device
        self.vocab = model.config.vocab_size

        # Static input buffers
        self.static_token = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        self.static_cache_pos = torch.zeros((1,), dtype=torch.long, device=device)
        # encoder hidden state as a static buffer (rewritten per window)
        self.static_enc_hidden = torch.zeros(enc_shape, dtype=dtype, device=device)
        # static output
        self.static_logits = torch.zeros((batch_size, self.vocab),
                                         dtype=torch.float32, device=device)
        self._graph = None
        self._cache = None  # set at capture; reused (reset) across windows

    def capture(self, cache):
        """Warmup + capture the decode forward into a CUDA graph."""
        model = self.model
        self._cache = cache

        # Discover model_inputs structure with a probe call (outside graph)
        enc_out = BaseModelOutput(last_hidden_state=self.static_enc_hidden)
        probe = model.prepare_inputs_for_generation(
            self.static_token,
            past_key_values=cache,
            use_cache=True,
            encoder_outputs=enc_out,
            cache_position=self.static_cache_pos,
            decoder_attention_mask=None,
        )
        self._input_keys = [k for k, v in probe.items() if isinstance(v, torch.Tensor)]
        # Static input buffers matching probe shapes/dtypes
        self._static_inputs = {}
        for k in self._input_keys:
            t = probe[k]
            self._static_inputs[k] = torch.empty_like(t)
            self._static_inputs[k].copy_(t)
        self._extra_kwargs = {k: v for k, v in probe.items() if not isinstance(v, torch.Tensor)}

        def forward_only():
            outputs = model(**{**self._extra_kwargs, **self._static_inputs})
            self.static_logits.copy_(outputs.logits[:, -1, :].float())

        # Warmup on a side stream (required for cudagraph capture safety)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                forward_only()
        torch.cuda.current_stream().wait_stream(s)

        # Capture
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            forward_only()

    def set_encoder_hidden(self, enc_hidden):
        """Copy a new encoder hidden state into the static buffer (per window)."""
        self.static_enc_hidden.copy_(enc_hidden)

    def replay(self, token, cache_position):
        """Write the only two per-step inputs into the static buffers, replay.

        The graph probe (see ``capture``) showed only two tensor inputs vary
        across decode steps — ``decoder_input_ids`` (the last token) and
        ``cache_position``; everything else (encoder outputs, cache, attention
        mask, position ids) is static and baked into the graph. So we skip
        ``prepare_inputs_for_generation`` entirely in the hot loop and copy the
        two directly.
        """
        self._static_inputs["decoder_input_ids"].copy_(token)
        self._static_inputs["cache_position"].copy_(cache_position)
        self._graph.replay()
        return self.static_logits  # (B, vocab)


# Module-level cache of (decoder, cache) keyed by (model, batch_size, cfg, cache_len)
# so one graph is captured per cache-length bucket and reused across windows.
_decoder_cache = {}


def clear_decoder_cache(model, *, min_batch_size=1):
    """Release captured graphs (and their caches) of `model` for batches of at least `min_batch_size` rows."""
    for key in list(_decoder_cache):
        if key[0] == id(model) and key[1] >= min_batch_size:
            del _decoder_cache[key]

# Decoder self-attention cache-length buckets. A static cache attends over its
# full allocated length every decode step, so we pick the smallest bucket that
# holds this window's prompt + generation headroom (a bigger cache = slower step).
# The last bucket is the model max.
_CACHE_BUCKETS = (384, 512, 768, 1024, 1280, 1536, 2048, 2560)
# Extra room reserved for generated tokens beyond the prompt when choosing a
# bucket. The prompt (lookback context) usually dominates the cache requirement;
# if a window generates past its bucket, model_generate_compiled retries it on a
# larger cache (see below), so this only needs to cover the common case.
_GEN_HEADROOM = 384


def _pick_bucket(prompt_len, model_max):
    """Smallest bucket >= prompt_len + headroom, capped at the model max."""
    need = min(prompt_len + _GEN_HEADROOM, model_max)
    for b in _CACHE_BUCKETS:
        if b >= need:
            return min(b, model_max)
    return model_max


def _bucket_ceil(need, model_max):
    """Smallest bucket >= need, capped at the model max (no generation headroom)."""
    for b in _CACHE_BUCKETS:
        if b >= need:
            return min(b, model_max)
    return model_max


def _get_decoder(model, batch_size, cfg_scale, enc_shape, dtype, cache_len):
    key = (id(model), batch_size, cfg_scale, cache_len)
    if key not in _decoder_cache:
        cache = get_cache(model, batch_size, 1, cfg_scale, max_cache_len=cache_len)
        decoder = CUDAGraphDecoder(model, batch_size, enc_shape, dtype)
        try:
            decoder.capture(cache)
        except Exception as e:
            raise CaptureError(str(e)) from e
        # After capture the cache holds garbage from the warmup forwards. The
        # decode loop calls _reset_cache + prefill before each window, which
        # restores correct state, so the capture corruption is harmless.
        _decoder_cache[key] = (decoder, cache)
    return _decoder_cache[key]


def _reset_cache(cache):
    """Reset the cache buffers for reuse (avoid realloc).

    Must go through EncoderDecoderCache.reset() (not the sub-caches directly) so
    the per-layer ``is_updated`` cross-attention flags are cleared too. Otherwise
    prefill sees ``is_updated=True`` (set during graph-capture warmup) and reuses
    the just-zeroed cross-attention K/V instead of recomputing it from the new
    window's encoder outputs — producing garbage logits.
    """
    cache.reset()


# Set on the first capture failure (e.g. a CUDA-like backend without working
# graph capture); all subsequent calls go straight to the stock generate.
_capture_unsupported = False


@torch.no_grad()
def model_generate_compiled(model, tokenizer, model_kwargs, generate_kwargs):
    """Custom decode loop with CUDA-graph-captured forward.

    Expects precomputed encoder hidden states as model_kwargs['encoder_outputs']
    (a (B, L_enc, D) tensor, see generation.precompute_encoder_outputs). If graph
    capture fails on this system, falls back to the stock generate permanently
    for this process.

    Batches decode until every row has emitted EOS; finished rows are filled with
    padding, like the stock generate. The captured graph has no attention mask, so
    batched prompts must have equal lengths (no padding), and CFG needs batch 1.
    """
    global _capture_unsupported
    if _capture_unsupported:
        return model_generate(model, tokenizer, model_kwargs, generate_kwargs)
    # Shallow copies so a capture-failure fallback still sees the kwargs consumed below
    fallback_args = (dict(model_kwargs), dict(generate_kwargs))

    model_kwargs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                    for k, v in model_kwargs.items()}
    model_kwargs = {k: v.to(model.dtype) if k != "inputs" and isinstance(v, torch.Tensor)
                    and v.dtype == torch.float32 else v for k, v in model_kwargs.items()}
    encoder_outputs = BaseModelOutput(last_hidden_state=model_kwargs.pop('encoder_outputs'))

    generate_kwargs.pop('precision', None)
    cfg_scale = generate_kwargs.pop('cfg_scale', 1.0)
    timeshift_bias = generate_kwargs.pop('timeshift_bias', 0)
    temperature = generate_kwargs.pop('temperature', 1.0)
    lookback_time = generate_kwargs.pop('lookback_time', 0.0)
    lookahead_time = generate_kwargs.pop('lookahead_time', 0.0)
    context_type = generate_kwargs.pop('context_type', None)
    do_sample = generate_kwargs.pop('do_sample', True)
    top_p = generate_kwargs.pop('top_p', 0.95)
    top_k = generate_kwargs.pop('top_k', 0)
    max_length = generate_kwargs.pop('max_length', 2560)
    playability_guardrail = generate_kwargs.pop('playability_guardrail', None)
    if context_type is not None:
        context_type = ContextType(context_type)

    decoder_input_ids = model_kwargs["decoder_input_ids"]
    decoder_attention_mask = model_kwargs.get("decoder_attention_mask")
    negative_prompt = model_kwargs.get("negative_prompt")
    negative_prompt_attention_mask = model_kwargs.get("negative_prompt_attention_mask")
    pad_token_id = getattr(tokenizer, 'pad_id', None)
    device = model.device

    eff_batch = decoder_input_ids.shape[0] * (2 if (cfg_scale > 1 and negative_prompt is not None) else 1)
    eos_token_ids = get_eos_token_id(tokenizer, lookback_time=lookback_time,
                                     lookahead_time=lookahead_time, context_type=context_type)
    logits_processor_list = build_logits_processors(tokenizer, cfg_scale, timeshift_bias, temperature, lookback_time)
    # Hoist MonotonicTimeShift, Temperature, and LookbackBias out of the generic
    # per-step LogitsProcessorList when CFG is off so the hot decode loop avoids
    # redundant clones, double logsumexp, and processor dispatch overhead.
    mono_mask = None
    lookback_warper = None
    inline_temperature = 1.0
    if cfg_scale <= 1:
        rest = []
        for p in logits_processor_list:
            if isinstance(p, MonotonicTimeShiftLogitsProcessor):
                mono_mask = _IncrementalMonotonicMask(tokenizer, device)
            elif isinstance(p, TemperatureLogitsWarper):
                inline_temperature = float(p.temperature)
            elif isinstance(p, LookbackBiasLogitsWarper):
                lookback_warper = p
            else:
                rest.append(p)
        logits_processor_list = LogitsProcessorList(rest)
    has_extra_processors = len(logits_processor_list) > 0

    prompt_len = decoder_input_ids.shape[1]
    b0 = decoder_input_ids.shape[0]
    if b0 > 1 and (cfg_scale > 1 or decoder_input_ids.eq(pad_token_id).any()):
        raise ValueError("Batched compiled decoding needs prompts without padding and no CFG")
    model_max = model.config.max_target_positions
    enc_hidden = encoder_outputs.last_hidden_state  # (B, L_enc, D)
    eos_set = set(eos_token_ids)
    eos_mask = None if b0 == 1 else torch.zeros(model.config.vocab_size, dtype=torch.bool, device=device)
    if eos_mask is not None:
        eos_mask[torch.tensor(eos_token_ids, device=device, dtype=torch.long)] = True
    # The true generation limit, matching the non-compiled path (which caps at
    # max_length and its full-size cache). We must never stop a window short of
    # this just because a bucket was too small.
    hard_cap = min(max_length, model_max)

    # Scalar CPU-side monotonic state for the common b0 == 1 path (avoids ~9 tiny GPU kernels/token).
    use_scalar_mono = mono_mask is not None and b0 == 1
    if use_scalar_mono:
        ts_start = mono_mask.ts_start
        ts_end = mono_mask.ts_end
        sos_set = set(mono_mask.sos_ids.tolist())
        prompt_init_ts = 0
        prompt_init_active = False
        for tok_val in decoder_input_ids[0].tolist():
            if tok_val in sos_set:
                prompt_init_active = False
            elif ts_start <= tok_val < ts_end:
                prompt_init_ts = tok_val
                prompt_init_active = True

    def _run_window(cache_len):
        """Prefill + captured decode with a given static-cache length.

        Returns (full_id_tensor, truncated) where ``truncated`` means the loop
        stopped because it filled the cache (``win_max``) rather than emitting EOS.
        A static cache attends over its full length every step, so a right-sized
        cache is cheaper; we start small and only grow on truncation (below).
        """
        win_max = min(hard_cap, cache_len)
        decoder, cache = _get_decoder(model, eff_batch, cfg_scale, enc_hidden.shape,
                                      model.dtype, cache_len)
        _reset_cache(cache)                    # fresh generation for this window
        decoder.set_encoder_hidden(enc_hidden)  # write this window's encoder state
        if mono_mask is not None and not use_scalar_mono:
            mono_mask.init_from_prompt(decoder_input_ids)  # reset per (re)attempt
        if playability_guardrail is not None:
            playability_guardrail.init_from_prompt(decoder_input_ids)

        # 1. PREFILL (eager) — process the whole prompt, fill the cache. Must use
        # the SAME cache object the graph references so decode steps see it.
        cache_position = torch.arange(prompt_len, device=device)
        prefill_inputs = model.prepare_inputs_for_generation(
            decoder_input_ids,
            past_key_values=cache,
            use_cache=True,
            encoder_outputs=encoder_outputs,
            decoder_attention_mask=decoder_attention_mask,
            negative_prompt=negative_prompt,
            negative_prompt_attention_mask=negative_prompt_attention_mask,
            cache_position=cache_position,
        )
        prefill_out = model(**prefill_inputs)
        last_logits = prefill_out.logits[:, -1, :].float()  # (B, vocab)

        # Preallocated id buffer + scalar step position (zero per-token allocations/H2D copies).
        id_buffer = torch.empty((b0, win_max), dtype=torch.long, device=device)
        id_buffer[:, :prompt_len] = decoder_input_ids
        step_pos = torch.tensor([prompt_len], device=device, dtype=torch.long)

        cur_len = prompt_len
        truncated = True
        done = torch.zeros(b0, dtype=torch.bool, device=device)  # only used for b0 > 1
        cur_ts = prompt_init_ts if use_scalar_mono else 0
        cur_mono_active = prompt_init_active if use_scalar_mono else False
        lb_end = lookback_warper.lookback_end if lookback_warper is not None else -1
        # 2. DECODE LOOP — `last_logits` holds the logits for the current position
        # (prefill output on entry, else the previous replay). Sample, check EOS,
        # then replay for the next position. The EOS token is kept (appended) so
        # downstream trimming matches HF.
        while cur_len < win_max:
            if inline_temperature != 1.0:
                proc_logits = last_logits / inline_temperature
            else:
                proc_logits = last_logits.clone() if (use_scalar_mono or playability_guardrail is not None) else last_logits
            if use_scalar_mono:
                if cur_mono_active and cur_ts > ts_start:
                    proc_logits[:, ts_start:cur_ts] = -float('inf')
            elif mono_mask is not None:
                proc_logits = mono_mask.apply(proc_logits)
            if has_extra_processors:
                proc_logits = logits_processor_list(id_buffer[:, :cur_len], proc_logits)
            if lookback_warper is not None:
                # Once monotonic time has passed lookback_end, all lookback tokens are
                # already -inf, making LookbackBiasLogitsWarper an exact mathematical no-op.
                if not (use_scalar_mono and cur_mono_active and cur_ts >= lb_end):
                    proc_logits = lookback_warper(id_buffer[:, :cur_len], proc_logits)
            if playability_guardrail is not None:
                proc_logits = playability_guardrail.apply(proc_logits)
            next_token = _sample(proc_logits, do_sample, top_p, top_k, 1.0)
            if b0 > 1:
                next_token = next_token.masked_fill(done.unsqueeze(1), pad_token_id)

            id_buffer[:, cur_len] = next_token.reshape(b0)
            cur_len += 1

            if playability_guardrail is not None:
                playability_guardrail.update(next_token)

            if b0 == 1:
                tok_id = int(next_token.item())
                if use_scalar_mono:
                    if ts_start <= tok_id < ts_end:
                        cur_ts = tok_id
                        cur_mono_active = True
                    elif tok_id in sos_set:
                        cur_mono_active = False
                if tok_id in eos_set:
                    truncated = False
                    break
            else:
                if mono_mask is not None:
                    mono_mask.update(next_token)
                done |= eos_mask[next_token.reshape(b0)]
                if done.all().item():
                    truncated = False
                    break
            last_logits = decoder.replay(next_token, step_pos)
            step_pos.add_(1)
        return id_buffer[:, :cur_len], truncated

    start_time = time.perf_counter()
    try:
        # Start with a small bucket sized for the common short-generation case.
        cache_len = _pick_bucket(prompt_len, model_max)
        result_gpu, truncated = _run_window(cache_len)
        # If the window filled its bucket without hitting EOS while the model was still
        # allowed to generate (bucket < hard_cap), the bucket was too small and we'd
        # otherwise emit a truncated sequence (seen with small lookahead, where windows
        # generate far more than the default headroom). Retry once with a cache big
        # enough for the full budget so compiled output matches the non-compiled path.
        if truncated and cache_len < hard_cap:
            cache_len = _bucket_ceil(hard_cap, model_max)
            result_gpu, truncated = _run_window(cache_len)
    except CaptureError as e:
        if b0 > 1 and isinstance(e.__cause__, torch.OutOfMemoryError):
            raise e.__cause__  # the batch is too large, which says nothing about graph support
        _capture_unsupported = True
        print(f"CUDA graph capture is not supported on this system; "
              f"falling back to the stock generate loop. ({e})")
        return model_generate(model, tokenizer, *fallback_args)
    elapsed = time.perf_counter() - start_time

    result = result_gpu.cpu()
    stats = _build_generation_stats(result, model_kwargs, pad_token_id, elapsed)
    return result, stats


def _sample(logits, do_sample, top_p, top_k, temperature):
    """Single-softmax top-p / top-k sampling without full-vocab scatter. Returns (B, 1) token tensor."""
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)
    if temperature != 1.0:
        logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        top_logits, top_idx = torch.topk(logits, k, dim=-1)
        probs = F.softmax(top_logits, dim=-1)
        if 0 < top_p < 1.0:
            remove = probs.cumsum(dim=-1) > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            probs = probs.masked_fill(remove, 0.0)
        sampled = torch.multinomial(probs.view(-1, probs.size(-1)), num_samples=1)
        return top_idx.gather(-1, sampled.view(probs.size(0), -1))
    if 0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        remove = sorted_probs.cumsum(dim=-1) > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sampled = torch.multinomial(sorted_probs.view(-1, sorted_probs.size(-1)), num_samples=1)
        return sorted_idx.gather(-1, sampled.view(sorted_probs.size(0), -1))
    probs = F.softmax(logits, dim=-1)
    sampled = torch.multinomial(probs.view(-1, probs.size(-1)), num_samples=1)
    return sampled.view(probs.size(0), -1)
