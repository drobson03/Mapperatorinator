"""Export Mappu to WebGPU/WASM-ready ONNX graphs (`encoder`, `cond`, `outer_step`, `micro_step`).

Architecture split for fast browser inference (`onnxruntime-web`):
  1. `encoder.onnx`     — runs once per song (stereo 128d spec + beat-grid -> h_fine, h_fine_down, beat_mask, cross_k, cross_v).
  2. `cond.onnx`        — runs once per generation (global_cond, mapper_id, tag_vec -> precomputed 12-layer AdaLN params).
                          Precomputing the 12 `ada` layers saves ~28.3M params from every autoregressive hit-object step!
  3. `outer_step.onnx`  — runs once per hit object with KV cache (returns z, s0, delta_logits, present_k, present_v).
  4. `micro_step.onnx`  — runs per micro-step 1..9 inside an object (embeds tokens, runs 3-layer depth transformer, returns all logits).

Usage:
  uv run --with onnx --with onnxruntime --with onnxscript --with onnxconverter-common \
    python -m mappu.engine.export_onnx --out-dir dist/onnx --quant fp16 int8
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mappu.engine.model import MappuModel, _apply_1d_rope, _modulate
from mappu.engine.pipeline import DEFAULT_MODEL_REPO, load_checkpoint
from mappu.engine.schema import CURSOR_STATE_DIM
from mappu.rhythm.grid import SLOTS_PER_BEAT


def _sdpa_explicit(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Explicit MatMul + Softmax + MatMul attention so ONNX export works identically across opsets & WebGPU."""
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, -1e4)
        else:
            scores = scores + attn_mask
    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


class _EncoderExport(nn.Module):
    """Spec-only full-song audio encoder + lookahead compression + 12-layer cross-KV precompute."""

    def __init__(self, model: MappuModel):
        super().__init__()
        self.enc = model.encoder
        self.lookahead_down = model.lookahead_down
        self.dec_blocks = model.dec_blocks

    def _run_fine_block(
        self,
        blk: nn.Module,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mask: torch.Tensor,
        win_mask: torch.Tensor,
        W: int,
    ) -> torch.Tensor:
        """Exact O(T * W) block-windowed sliding attention (|i - j| <= W) — avoids O(T^2) SafeInt overflow."""
        B, T, D = x.shape
        n_blk = T // W
        H = blk.n_heads
        Dh = blk.head_dim

        h = blk.norm1(x)
        qkv = blk.qkv(h).view(B, T, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_1d_rope(blk.q_norm(q).transpose(1, 2), cos, sin)  # (B, H, T, Dh)
        k = _apply_1d_rope(blk.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        q_blk = q.view(B, H, n_blk, W, Dh)
        k_blk = k.view(B, H, n_blk, W, Dh)
        v_blk = v.view(B, H, n_blk, W, Dh)

        # Pad 1 zero block on left and right along n_blk (dim=2) -> gather [b-1, b, b+1] (3*W keys per block)
        zero_blk = torch.zeros((B, H, 1, W, Dh), dtype=k.dtype, device=k.device)
        k_pad = torch.cat([zero_blk, k_blk, zero_blk], dim=2)
        v_pad = torch.cat([zero_blk, v_blk, zero_blk], dim=2)
        k_win = torch.cat([k_pad[:, :, :-2], k_pad[:, :, 1:-1], k_pad[:, :, 2:]], dim=3)  # (B, H, n_blk, 3*W, Dh)
        v_win = torch.cat([v_pad[:, :, :-2], v_pad[:, :, 1:-1], v_pad[:, :, 2:]], dim=3)

        attn = _sdpa_explicit(q_blk, k_win, v_win, attn_mask=win_mask)  # (B, H, n_blk, W, Dh)
        attn = attn.reshape(B, H, T, Dh).transpose(1, 2).contiguous().view(B, T, D)
        x = x + blk.proj(attn)
        mask_f = slot_mask.unsqueeze(-1).to(x.dtype)
        x = x + blk.conv(blk.norm_conv(x), mask_f=mask_f)
        x = x + blk.mlp(blk.norm2(x))
        return x * mask_f

    def _run_coarse_block(
        self,
        blk: nn.Module,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, M, D = x.shape
        h = blk.norm1(x)
        qkv = blk.qkv(h).view(B, M, 3, blk.n_heads, blk.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_1d_rope(blk.q_norm(q).transpose(1, 2), cos, sin)
        k = _apply_1d_rope(blk.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        attn = _sdpa_explicit(q, k, v, attn_mask=beat_mask[:, None, None, :])
        attn = attn.transpose(1, 2).contiguous().view(B, M, D)
        x = x + blk.proj(attn)
        x = x + blk.mlp(blk.norm2(x))
        return x * beat_mask.unsqueeze(-1).to(x.dtype)

    def forward(
        self,
        spec: torch.Tensor,
        grid_cond: torch.Tensor,
        beat_pos: torch.Tensor,
        slot_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = spec.shape
        M = T // SLOTS_PER_BEAT
        D = self.enc.cfg.d_model
        W = self.enc.cfg.enc_window

        x = self.enc.in_proj(torch.cat([spec, grid_cond], dim=-1))
        x = x * slot_mask.unsqueeze(-1).to(x.dtype)

        fine_pos = torch.arange(T, device=x.device, dtype=torch.float32).unsqueeze(0).expand(B, T)
        f_cos, f_sin = self.enc.fine_rope(fine_pos)

        # Build exact O(T * W) local block-window mask (B, 1, n_blk, W, 3*W) — T must be a multiple of W (96)
        n_blk = T // W
        m_blk = slot_mask.view(B, n_blk, W)
        false_blk = torch.zeros((B, 1, W), dtype=torch.bool, device=x.device)
        m_pad = torch.cat([false_blk, m_blk, false_blk], dim=1)
        m_win = torch.cat([m_pad[:, :-2], m_pad[:, 1:-1], m_pad[:, 2:]], dim=2)  # (B, n_blk, 3*W)

        qi = torch.arange(W, device=x.device) + W
        kj = torch.arange(3 * W, device=x.device)
        rel_win = (qi[:, None] - kj[None, :]).abs() <= W       # (W, 3*W)
        rel_eye = qi[:, None] == kj[None, :]                   # (W, 3*W)
        win_mask = (rel_win[None, None, None, :, :] & m_win[:, None, :, None, :]) | rel_eye[None, None, None, :, :]

        for blk in self.enc.fine_pre:
            x = self._run_fine_block(blk, x, f_cos, f_sin, slot_mask, win_mask, W)

        beat_mask = slot_mask.view(B, M, SLOTS_PER_BEAT).any(dim=-1)
        h_beat = self.enc.pool_proj(x.view(B, M, SLOTS_PER_BEAT * D))
        h_beat = h_beat * beat_mask.unsqueeze(-1).to(h_beat.dtype)

        beat_pos_coarse = beat_pos.view(B, M, SLOTS_PER_BEAT).mean(dim=-1)
        c_cos, c_sin = self.enc.coarse_rope(beat_pos_coarse)
        for blk in self.enc.coarse_blocks:
            h_beat = self._run_coarse_block(blk, h_beat, c_cos, c_sin, beat_mask)

        up = self.enc.upsample_proj(h_beat).unsqueeze(2).expand(B, M, SLOTS_PER_BEAT, D).reshape(B, T, D)
        x = (x + self.enc.upsample_gate.tanh() * up) * slot_mask.unsqueeze(-1).to(x.dtype)

        for blk in self.enc.fine_post:
            x = self._run_fine_block(blk, x, f_cos, f_sin, slot_mask, win_mask, W)

        h_fine = self.enc.out_fine_norm(x)
        h_beat = self.enc.out_beat_norm(h_beat)
        h_fine_down = self.lookahead_down(h_fine)

        k_list, v_list = [], []
        for blk in self.dec_blocks:
            kx, vx = blk.precompute_cross_kv(h_beat)
            k_list.append(kx)
            v_list.append(vx)
        cross_k = torch.stack(k_list, dim=0)  # (L, 1, H, M, Dh)
        cross_v = torch.stack(v_list, dim=0)  # (L, 1, H, M, Dh)
        return h_fine, h_fine_down, beat_mask, cross_k, cross_v


class _CondExport(nn.Module):
    """Precompute global conditioning + all 12 layers' AdaLN-Zero shift/scale/gate chunks once per generation."""

    def __init__(self, model: MappuModel):
        super().__init__()
        self.model = model

    def forward(
        self,
        global_cond: torch.Tensor,
        mapper_id: torch.Tensor,
        tag_vec: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.model.build_cond(global_cond, mapper_id, tag_vec)  # (B, D)
        D = self.model.cfg.d_model
        ada_layers = [blk.ada(cond).view(cond.shape[0], 9, D) for blk in self.model.dec_blocks]
        return torch.stack(ada_layers, dim=0)  # (n_layers, B, 9, D)


class _OuterStepExport(nn.Module):
    """Single KV-cached outer decoder step + micro-step 0 (delta logits), reading precomputed AdaLN chunks."""

    def __init__(self, model: MappuModel):
        super().__init__()
        self.model = model

    def _run_inner_block(self, blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
        N, S, D = x.shape
        h = blk.norm1(x)
        qkv = blk.qkv(h).view(N, S, 3, blk.n_heads, blk.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        attn = _sdpa_explicit(q, k, v, attn_mask=None)  # S == 1 here
        attn = attn.transpose(1, 2).contiguous().view(N, S, D)
        x = x + blk.proj(attn)
        x = x + blk.mlp(blk.norm2(x))
        return x

    def forward(
        self,
        step_idx: torch.Tensor,       # (1,) float32
        is_bos: torch.Tensor,         # (1,) bool
        prev_tokens: torch.Tensor,    # (B, 11) int64
        cursor_state: torch.Tensor,   # (B, 11) float32
        la_raw: torch.Tensor,         # (B, 14*64=896) float32
        step_beat_pos: torch.Tensor,  # (B,) float32
        ada_params: torch.Tensor,     # (L, B, 9, D) float32
        beat_mask: torch.Tensor,      # (1, M) bool
        cross_k: torch.Tensor,        # (L, 1, H, M, Dh)
        cross_v: torch.Tensor,        # (L, 1, H, M, Dh)
        past_k: torch.Tensor,         # (L, B, H, S_past, Dh)
        past_v: torch.Tensor,         # (L, B, H, S_past, Dh)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = cursor_state.shape[0]
        D = self.model.cfg.d_model

        obj_emb = self.model.embed_object_summary(
            prev_tokens[:, 0],
            prev_tokens[:, 1],
            prev_tokens[:, 2],
            prev_tokens[:, 3],
            prev_tokens[:, 4],
            prev_tokens[:, 5],
            prev_tokens[:, 6],
            prev_tokens[:, 7],
            prev_tokens[:, 8],
            prev_tokens[:, 9],
            prev_tokens[:, 10],
        )
        bos_emb = self.model.bos_obj_emb.squeeze(1).expand(B, D)
        prev_obj_emb = torch.where(is_bos.view(1, 1), bos_emb, obj_emb)

        la = self.model.lookahead_proj(la_raw).unsqueeze(1)
        x = self.model.dec_in_norm(
            prev_obj_emb.unsqueeze(1) + self.model.cursor_proj(cursor_state).unsqueeze(1) + la
        )

        pos_idx = step_idx.view(1, 1).expand(B, 1)
        rope_tables = self.model.dec_rope.compute_cos_sin(step_beat_pos.view(B, 1), pos_idx=pos_idx, dtype=x.dtype)

        new_k_list, new_v_list = [], []
        bm_exp = beat_mask[:, None, None, :]  # (1, 1, 1, M) broadcasts over B

        for i, blk in enumerate(self.model.dec_blocks):
            ada_i = ada_params[i]  # (B, 9, D)
            sh1, sc1, g1 = ada_i[:, 0], ada_i[:, 1], ada_i[:, 2]
            shx, scx, gx = ada_i[:, 3], ada_i[:, 4], ada_i[:, 5]
            sh2, sc2, g2 = ada_i[:, 6], ada_i[:, 7], ada_i[:, 8]

            # 1. Self-Attention with KV cache
            h = _modulate(blk.norm1(x), sh1, sc1)
            qkv = blk.qkv(h).view(B, 1, 3, blk.n_heads, blk.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = blk.q_norm(q).transpose(1, 2)
            k = blk.k_norm(k).transpose(1, 2)
            q, k = self.model.dec_rope.apply(q, k, rope_tables)
            v = v.transpose(1, 2)

            k_cat = torch.cat([past_k[i], k], dim=2)
            v_cat = torch.cat([past_v[i], v], dim=2)
            new_k_list.append(k_cat)
            new_v_list.append(v_cat)

            attn = _sdpa_explicit(q, k_cat, v_cat, attn_mask=None)
            attn = attn.transpose(1, 2).contiguous().view(B, 1, D)
            x = x + g1.unsqueeze(1) * blk.proj(attn)

            # 2. Cross-Attention to precomputed coarse-beat KVs (broadcast batch dim 1 -> B)
            hx = _modulate(blk.norm_x(x), shx, scx)
            qx = blk.qx_norm(blk.q_x(hx).view(B, 1, blk.n_heads, blk.head_dim)).transpose(1, 2)
            kx = cross_k[i].expand(B, -1, -1, -1)
            vx = cross_v[i].expand(B, -1, -1, -1)
            x_attn = _sdpa_explicit(qx, kx, vx, attn_mask=bm_exp)
            x_attn = x_attn.transpose(1, 2).contiguous().view(B, 1, D)
            x = x + gx.unsqueeze(1) * blk.proj_x(x_attn)

            # 3. SwiGLU MLP
            hm = _modulate(blk.norm2(x), sh2, sc2)
            x = x + g2.unsqueeze(1) * blk.mlp(hm)

        z = self.model.dec_out_norm(x).squeeze(1)  # (B, D)
        present_k = torch.stack(new_k_list, dim=0)
        present_v = torch.stack(new_v_list, dim=0)

        # Micro-step 0 fused: compute s0 and delta_logits right away
        mh = self.model.micro_head
        s0 = mh.z_proj(z).unsqueeze(1)  # (B, 1, d_inner)
        h0 = s0 + mh.pos_emb[:, :1, :]
        for iblk in mh.blocks:
            h0 = self._run_inner_block(iblk, h0)
        h0_last = mh.out_norm(h0)[:, -1]
        delta_logits = mh.head_delta(h0_last)
        return z, s0, delta_logits, present_k, present_v


class _MicroStepExport(nn.Module):
    """Single micro-step `stage in 1..9`: embeds the new token pair, appends to `seq_prev`, runs depth transformer."""

    def __init__(self, model: MappuModel):
        super().__init__()
        self.mh = model.micro_head

    def _run_inner_block(self, blk: nn.Module, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        N, S, D = x.shape
        h = blk.norm1(x)
        qkv = blk.qkv(h).view(N, S, 3, blk.n_heads, blk.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        attn = _sdpa_explicit(q, k, v, attn_mask=causal_mask)
        attn = attn.transpose(1, 2).contiguous().view(N, S, D)
        x = x + blk.proj(attn)
        x = x + blk.mlp(blk.norm2(x))
        return x

    def forward(
        self,
        seq_prev: torch.Tensor,   # (B, S_prev, d_inner)
        stage: torch.Tensor,      # (1,) int64 in 1..9
        tok_a: torch.Tensor,      # (B,) int64
        tok_b: torch.Tensor,      # (B,) int64
        res_val: torch.Tensor,    # (B,) float32
        cur_audio: torch.Tensor,  # (B, d_model) float32
    ) -> tuple[torch.Tensor, ...]:
        mh = self.mh
        st = stage.view(1, 1)

        # Clamp indices safely per embedding table so every branch is in-bounds regardless of active stage
        e1 = mh.emb_delta(tok_a.clamp(0, mh.emb_delta.num_embeddings - 1)) + mh.cur_audio_proj(cur_audio)
        e2 = mh.emb_type_nc(tok_a.clamp(0, mh.emb_type_nc.num_embeddings - 1))
        e3 = mh.emb_span(tok_a.clamp(0, mh.emb_span.num_embeddings - 1)) + mh.emb_repeat(tok_b.clamp(0, mh.emb_repeat.num_embeddings - 1))
        e4 = mh.emb_sv(tok_a.clamp(0, mh.emb_sv.num_embeddings - 1))
        e5 = mh.emb_dist(tok_a.clamp(0, mh.emb_dist.num_embeddings - 1)) + mh.proj_dist_res(res_val.unsqueeze(-1))
        e6 = mh.emb_angle(tok_a.clamp(0, mh.emb_angle.num_embeddings - 1)) + mh.proj_angle_res(res_val.unsqueeze(-1))
        e7 = mh.emb_exit_ang(tok_a.clamp(0, mh.emb_exit_ang.num_embeddings - 1))
        e8 = mh.emb_chord_ratio(tok_a.clamp(0, mh.emb_chord_ratio.num_embeddings - 1)) + mh.emb_c1_along(tok_b.clamp(0, mh.emb_c1_along.num_embeddings - 1))
        e9 = mh.emb_c1_perp(tok_a.clamp(0, mh.emb_c1_perp.num_embeddings - 1)) + mh.emb_c2_along(tok_b.clamp(0, mh.emb_c2_along.num_embeddings - 1))

        s_new = e1
        s_new = torch.where(st == 2, e2, s_new)
        s_new = torch.where(st == 3, e3, s_new)
        s_new = torch.where(st == 4, e4, s_new)
        s_new = torch.where(st == 5, e5, s_new)
        s_new = torch.where(st == 6, e6, s_new)
        s_new = torch.where(st == 7, e7, s_new)
        s_new = torch.where(st == 8, e8, s_new)
        s_new = torch.where(st == 9, e9, s_new)

        seq_out = torch.cat([seq_prev, s_new.unsqueeze(1)], dim=1)
        S = seq_out.shape[1]
        h = seq_out + mh.pos_emb[:, :S, :]

        idx = torch.arange(S, device=seq_out.device)
        causal_mask = (idx[None, :] <= idx[:, None])[None, None, :, :]
        for blk in mh.blocks:
            h = self._run_inner_block(blk, h, causal_mask)
        h_last = mh.out_norm(h)[:, -1]

        return (
            seq_out,
            mh.head_type_nc(h_last),
            mh.head_span(h_last),
            mh.head_repeat(h_last),
            mh.head_sv(h_last),
            mh.head_dist(h_last),
            0.5 * torch.tanh(mh.head_dist_res(h_last).squeeze(-1)),
            mh.head_angle(h_last),
            0.5 * torch.tanh(mh.head_angle_res(h_last).squeeze(-1)),
            mh.head_exit_ang(h_last),
            mh.head_chord_ratio(h_last),
            mh.head_c1_along(h_last),
            mh.head_c1_perp(h_last),
            mh.head_c2_along(h_last),
            mh.head_c2_perp(h_last),
        )


def _export_graph(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    out_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset: int = 18,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            module,
            args,
            str(out_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )


def _convert_fp16(src_path: Path, dst_path: Path) -> None:
    """Convert float32 weight initializers to float16 with explicit Cast-to-float32 on read.

    Halves download & memory footprint (~260 MB) while keeping RoPE, RMSNorm, and Softmax
    in full float32 precision with guaranteed ONNX Runtime WebGPU & WASM type safety.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(src_path))
    graph = m.graph
    cast_nodes = []
    casted_names: dict[str, str] = {}

    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < 256:
            continue
        arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
        orig_name = init.name
        fp16_name = f"{orig_name}__fp16"
        new_init = numpy_helper.from_array(arr16, name=fp16_name)
        init.CopyFrom(new_init)
        casted_names[orig_name] = fp16_name
        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[orig_name],
                to=TensorProto.FLOAT,
                name=f"Cast_fp16_to_fp32_{len(cast_nodes)}",
            )
        )

    if cast_nodes:
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing)

    onnx.save(m, str(dst_path))


def _quantize_int8(src_path: Path, dst_path: Path) -> None:
    """Symmetric per-channel weight-only INT8 quantization via standard `DequantizeLinear`.

    Shrinks total model size to ~130 MB (~4x smaller than FP32) while keeping 100% compatibility
    with ONNX Runtime WebGPU and WASM execution providers (no CPU-only MatMulInteger ops).
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(src_path))
    graph = m.graph
    deq_nodes = []
    extra_inits = []

    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.ndim < 2 or arr.size < 1024:
            continue
        # Per-channel symmetric int8 along axis 0 (works cleanly for Linear/MatMul/Conv/Embedding weights)
        reduce_axes = tuple(range(1, arr.ndim))
        max_abs = np.max(np.abs(arr), axis=reduce_axes)
        scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
        bcast_shape = (arr.shape[0],) + (1,) * (arr.ndim - 1)
        q = np.clip(np.round(arr / scale.reshape(bcast_shape)), -127, 127).astype(np.int8)

        orig_name = init.name
        q_name = f"{orig_name}__int8"
        s_name = f"{orig_name}__scale"
        init.CopyFrom(numpy_helper.from_array(q, name=q_name))
        extra_inits.append(numpy_helper.from_array(scale, name=s_name))
        deq_nodes.append(
            helper.make_node(
                "DequantizeLinear",
                inputs=[q_name, s_name],
                outputs=[orig_name],
                axis=0,
                name=f"Deq_int8_{len(deq_nodes)}",
            )
        )

    if deq_nodes:
        graph.initializer.extend(extra_inits)
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(deq_nodes)
        graph.node.extend(existing)

    onnx.save(m, str(dst_path))


def export_mappu_onnx(
    *,
    ckpt_path: str | Path | None = None,
    out_dir: str | Path,
    variants: tuple[str, ...] = ("fp32", "fp16", "int8"),
    opset: int = 18,
) -> dict[str, Any]:
    """Export Mappu to ONNX (`encoder`, `cond`, `outer_step`, `micro_step`) and optional fp16/int8 variants."""
    out_root = Path(out_dir)
    fp32_dir = out_root / "fp32"
    fp32_dir.mkdir(parents=True, exist_ok=True)

    model = load_checkpoint(ckpt_path, device="cpu", use_ema=True).float().eval()
    cfg = model.cfg
    D = cfg.d_model
    H = cfg.n_heads
    Dh = D // H
    L = cfg.dec_layers

    # 1. encoder.onnx (T must be a multiple of enc_window=96; use 3 blocks so n_blk traces dynamically)
    T_dum = 288
    M_dum = T_dum // SLOTS_PER_BEAT
    enc_mod = _EncoderExport(model).eval()
    _export_graph(
        enc_mod,
        (
            torch.zeros(1, T_dum, cfg.spec_dim),
            torch.zeros(1, T_dum, cfg.grid_cond_dim),
            torch.linspace(0.0, float(M_dum), T_dum).unsqueeze(0),
            torch.ones(1, T_dum, dtype=torch.bool),
        ),
        fp32_dir / "encoder.onnx",
        input_names=["spec", "grid_cond", "beat_pos", "slot_mask"],
        output_names=["h_fine", "h_fine_down", "beat_mask", "cross_k", "cross_v"],
        dynamic_axes={
            "spec": {1: "T"},
            "grid_cond": {1: "T"},
            "beat_pos": {1: "T"},
            "slot_mask": {1: "T"},
            "h_fine": {1: "T"},
            "h_fine_down": {1: "T"},
            "beat_mask": {1: "M"},
            "cross_k": {3: "M"},
            "cross_v": {3: "M"},
        },
        opset=opset,
    )

    # 2. cond.onnx
    B_dum = 2
    cond_mod = _CondExport(model).eval()
    _export_graph(
        cond_mod,
        (
            torch.zeros(B_dum, cfg.global_cond_dim),
            torch.zeros(B_dum, dtype=torch.long),
            torch.zeros(B_dum, cfg.tag_dim),
        ),
        fp32_dir / "cond.onnx",
        input_names=["global_cond", "mapper_id", "tag_vec"],
        output_names=["ada_params"],
        dynamic_axes={
            "global_cond": {0: "B"},
            "mapper_id": {0: "B"},
            "tag_vec": {0: "B"},
            "ada_params": {1: "B"},
        },
        opset=opset,
    )

    # 3. outer_step.onnx
    S_past_dum = 3
    outer_mod = _OuterStepExport(model).eval()
    _export_graph(
        outer_mod,
        (
            torch.tensor([float(S_past_dum)], dtype=torch.float32),
            torch.tensor([False], dtype=torch.bool),
            torch.zeros(B_dum, 11, dtype=torch.long),
            torch.zeros(B_dum, CURSOR_STATE_DIM, dtype=torch.float32),
            torch.zeros(B_dum, 14 * 64, dtype=torch.float32),
            torch.zeros(B_dum, dtype=torch.float32),
            torch.zeros(L, B_dum, 9, D, dtype=torch.float32),
            torch.ones(1, M_dum, dtype=torch.bool),
            torch.zeros(L, 1, H, M_dum, Dh, dtype=torch.float32),
            torch.zeros(L, 1, H, M_dum, Dh, dtype=torch.float32),
            torch.zeros(L, B_dum, H, S_past_dum, Dh, dtype=torch.float32),
            torch.zeros(L, B_dum, H, S_past_dum, Dh, dtype=torch.float32),
        ),
        fp32_dir / "outer_step.onnx",
        input_names=[
            "step_idx", "is_bos", "prev_tokens", "cursor_state", "la_raw",
            "step_beat_pos", "ada_params", "beat_mask", "cross_k", "cross_v",
            "past_k", "past_v",
        ],
        output_names=["z", "s0", "delta_logits", "present_k", "present_v"],
        dynamic_axes={
            "prev_tokens": {0: "B"},
            "cursor_state": {0: "B"},
            "la_raw": {0: "B"},
            "step_beat_pos": {0: "B"},
            "ada_params": {1: "B"},
            "beat_mask": {1: "M"},
            "cross_k": {3: "M"},
            "cross_v": {3: "M"},
            "past_k": {1: "B", 3: "S_past"},
            "past_v": {1: "B", 3: "S_past"},
            "z": {0: "B"},
            "s0": {0: "B"},
            "delta_logits": {0: "B"},
            "present_k": {1: "B", 3: "S_total"},
            "present_v": {1: "B", 3: "S_total"},
        },
        opset=opset,
    )

    # 4. micro_step.onnx
    micro_mod = _MicroStepExport(model).eval()
    _export_graph(
        micro_mod,
        (
            torch.zeros(B_dum, 2, cfg.d_inner, dtype=torch.float32),
            torch.tensor([2], dtype=torch.long),
            torch.zeros(B_dum, dtype=torch.long),
            torch.zeros(B_dum, dtype=torch.long),
            torch.zeros(B_dum, dtype=torch.float32),
            torch.zeros(B_dum, D, dtype=torch.float32),
        ),
        fp32_dir / "micro_step.onnx",
        input_names=["seq_prev", "stage", "tok_a", "tok_b", "res_val", "cur_audio"],
        output_names=[
            "seq_out",
            "type_nc", "span", "repeat", "sv",
            "dist", "dist_res", "angle", "angle_res",
            "exit_ang", "chord_ratio", "c1_along", "c1_perp", "c2_along", "c2_perp",
        ],
        dynamic_axes={
            "seq_prev": {0: "B", 1: "S_prev"},
            "tok_a": {0: "B"},
            "tok_b": {0: "B"},
            "res_val": {0: "B"},
            "cur_audio": {0: "B"},
            "seq_out": {0: "B", 1: "S_out"},
            "type_nc": {0: "B"},
            "span": {0: "B"},
            "repeat": {0: "B"},
            "sv": {0: "B"},
            "dist": {0: "B"},
            "dist_res": {0: "B"},
            "angle": {0: "B"},
            "angle_res": {0: "B"},
            "exit_ang": {0: "B"},
            "chord_ratio": {0: "B"},
            "c1_along": {0: "B"},
            "c1_perp": {0: "B"},
            "c2_along": {0: "B"},
            "c2_perp": {0: "B"},
        },
        opset=opset,
    )

    names = ("encoder.onnx", "cond.onnx", "outer_step.onnx", "micro_step.onnx")
    summary: dict[str, Any] = {"config": cfg.to_dict(), "variants": {}}
    summary["variants"]["fp32"] = {n: round((fp32_dir / n).stat().st_size / 1e6, 2) for n in names}

    if "fp16" in variants:
        fp16_dir = out_root / "fp16"
        fp16_dir.mkdir(parents=True, exist_ok=True)
        for n in names:
            _convert_fp16(fp32_dir / n, fp16_dir / n)
        summary["variants"]["fp16"] = {n: round((fp16_dir / n).stat().st_size / 1e6, 2) for n in names}

    if "int8" in variants:
        int8_dir = out_root / "int8"
        int8_dir.mkdir(parents=True, exist_ok=True)
        for n in names:
            _quantize_int8(fp32_dir / n, int8_dir / n)
        summary["variants"]["int8"] = {n: round((int8_dir / n).stat().st_size / 1e6, 2) for n in names}

    (out_root / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


@torch.no_grad()
def verify_onnx_parity(
    ckpt_path: str | Path | None,
    onnx_dir: str | Path,
) -> dict[str, float]:
    """Compare PyTorch `MappuModel` vs ONNX Runtime across encoder, cond, 3 KV-cached outer steps, and micro steps."""
    import onnxruntime as ort

    onnx_dir = Path(onnx_dir)
    model = load_checkpoint(ckpt_path, device="cpu", use_ema=True).float().eval()
    cfg = model.cfg
    D, H, L = cfg.d_model, cfg.n_heads, cfg.dec_layers
    Dh = D // H

    torch.manual_seed(123)
    T = 480  # 5 * enc_window(96) = 40 beats (different from dummy T=288 to verify dynamic n_blk)
    B = 2
    spec = torch.randn(1, T, cfg.spec_dim)
    grid_cond = torch.randn(1, T, cfg.grid_cond_dim)
    beat_pos = torch.linspace(0.0, 40.0, T).unsqueeze(0)
    slot_mask = torch.ones(1, T, dtype=torch.bool)
    slot_mask[0, -5:] = False

    gc = torch.randn(B, cfg.global_cond_dim)
    mid = torch.tensor([0, 42], dtype=torch.long)
    tvec = torch.zeros(B, cfg.tag_dim)
    tvec[0, 3] = 1.0

    # PyTorch reference
    enc_pt = model.encode_song(spec, grid_cond, beat_pos, slot_mask)
    cond_pt = model.build_cond(gc, mid, tvec)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    s_enc = ort.InferenceSession(str(onnx_dir / "encoder.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    s_cond = ort.InferenceSession(str(onnx_dir / "cond.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    s_out = ort.InferenceSession(str(onnx_dir / "outer_step.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    s_mic = ort.InferenceSession(str(onnx_dir / "micro_step.onnx"), sess_opts, providers=["CPUExecutionProvider"])

    h_fine_o, h_down_o, bmask_o, ck_o, cv_o = s_enc.run(
        None,
        {
            "spec": spec.numpy(),
            "grid_cond": grid_cond.numpy(),
            "beat_pos": beat_pos.numpy(),
            "slot_mask": slot_mask.numpy(),
        },
    )
    enc_max_err = float(np.max(np.abs(h_fine_o - enc_pt["h_fine"].numpy())))

    [ada_o] = s_cond.run(
        None,
        {"global_cond": gc.numpy(), "mapper_id": mid.numpy(), "tag_vec": tvec.numpy()},
    )

    # Expand encoder cache for PyTorch B=2
    enc_pt_b = {
        "h_fine": enc_pt["h_fine"].expand(B, -1, -1),
        "h_fine_down": enc_pt["h_fine_down"].expand(B, -1, -1),
        "h_beat": enc_pt["h_beat"].expand(B, -1, -1),
        "beat_mask": enc_pt["beat_mask"].expand(B, -1),
        "cross_kvs": [(kx.expand(B, -1, -1, -1), vx.expand(B, -1, -1, -1)) for kx, vx in enc_pt["cross_kvs"]],
    }
    kv_pt: list[dict[str, torch.Tensor]] = [{} for _ in range(L)]
    past_k = np.zeros((L, B, H, 0, Dh), dtype=np.float32)
    past_v = np.zeros((L, B, H, 0, Dh), dtype=np.float32)
    la_offs = model.lookahead_offsets.numpy()

    delta_errs = []
    type_errs = []
    dist_errs = []
    prev_toks = np.zeros((B, 11), dtype=np.int64)

    for step_i in range(3):
        cstate = torch.randn(B, CURSOR_STATE_DIM)
        p_slots = torch.tensor([step_i * 6, step_i * 4 + 2], dtype=torch.long)
        s_bp = torch.tensor([float(beat_pos[0, s]) for s in p_slots], dtype=torch.float32)

        if step_i == 0:
            prev_emb_pt = model.bos_obj_emb.squeeze(1).expand(B, D)
        else:
            pt_t = torch.from_numpy(prev_toks)
            prev_emb_pt = model.embed_object_summary(*[pt_t[:, j] for j in range(11)])

        z_pt = model.decode_step(
            step_idx=step_i,
            prev_obj_emb=prev_emb_pt,
            cursor_state=cstate,
            prev_end_slot=p_slots,
            step_beat_pos=s_bp,
            cond=cond_pt,
            enc_cache=enc_pt_b,
            kv_caches=kv_pt,
        )
        mh = model.micro_head
        s0_pt = mh.z_proj(z_pt).unsqueeze(1)
        dlog_pt = mh.head_delta(mh.run_prefix(s0_pt)[:, -1]).numpy()

        # Gather 14 lookahead slots in numpy (same as JS will do!)
        la_idx = np.clip(p_slots.numpy()[:, None] + la_offs[None, :], 0, T - 1)
        la_raw = h_down_o[0][la_idx].reshape(B, 14 * 64).astype(np.float32)

        z_o, s0_o, dlog_o, past_k, past_v = s_out.run(
            None,
            {
                "step_idx": np.array([float(step_i)], dtype=np.float32),
                "is_bos": np.array([step_i == 0], dtype=bool),
                "prev_tokens": prev_toks,
                "cursor_state": cstate.numpy(),
                "la_raw": la_raw,
                "step_beat_pos": s_bp.numpy(),
                "ada_params": ada_o,
                "beat_mask": bmask_o,
                "cross_k": ck_o,
                "cross_v": cv_o,
                "past_k": past_k,
                "past_v": past_v,
            },
        )
        delta_errs.append(float(np.max(np.abs(dlog_o - dlog_pt))))

        # Micro-step 1 (delta -> type_nc)
        dtok = np.array([6, 12], dtype=np.int64)
        cur_a_np = h_fine_o[0][np.clip(p_slots.numpy() + dtok, 0, T - 1)]
        s1_pt = (mh.emb_delta(torch.from_numpy(dtok)) + mh.cur_audio_proj(torch.from_numpy(cur_a_np))).unsqueeze(1)
        seq_pt = torch.cat([s0_pt, s1_pt], dim=1)
        tlog_pt = mh.head_type_nc(mh.run_prefix(seq_pt)[:, -1]).numpy()

        m_out1 = s_mic.run(
            None,
            {
                "seq_prev": s0_o,
                "stage": np.array([1], dtype=np.int64),
                "tok_a": dtok,
                "tok_b": np.zeros(B, dtype=np.int64),
                "res_val": np.zeros(B, dtype=np.float32),
                "cur_audio": cur_a_np,
            },
        )
        seq_o = m_out1[0]
        type_errs.append(float(np.max(np.abs(m_out1[1] - tlog_pt))))

        # Micro-steps 2, 3, 4 (-> dist)
        tnc = np.array([0, 2], dtype=np.int64)
        sp = np.array([0, 6], dtype=np.int64)
        rp = np.array([0, 0], dtype=np.int64)
        sv = np.array([12, 14], dtype=np.int64)
        for st_idx, ta, tb, emb_pt in (
            (2, tnc, np.zeros(B, dtype=np.int64), mh.emb_type_nc(torch.from_numpy(tnc))),
            (3, sp, rp, mh.emb_span(torch.from_numpy(sp)) + mh.emb_repeat(torch.from_numpy(rp))),
            (4, sv, np.zeros(B, dtype=np.int64), mh.emb_sv(torch.from_numpy(sv))),
        ):
            seq_pt = torch.cat([seq_pt, emb_pt.unsqueeze(1)], dim=1)
            m_out = s_mic.run(
                None,
                {
                    "seq_prev": seq_o,
                    "stage": np.array([st_idx], dtype=np.int64),
                    "tok_a": ta,
                    "tok_b": tb,
                    "res_val": np.zeros(B, dtype=np.float32),
                    "cur_audio": cur_a_np,
                },
            )
            seq_o = m_out[0]
        dist_pt = mh.head_dist(mh.run_prefix(seq_pt)[:, -1]).numpy()
        dist_errs.append(float(np.max(np.abs(m_out[5] - dist_pt))))

        prev_toks[:, 0] = dtok
        prev_toks[:, 1] = tnc
        prev_toks[:, 2] = sp
        prev_toks[:, 3] = rp
        prev_toks[:, 4] = sv

    return {
        "encoder_max_abs_err": round(enc_max_err, 6),
        "delta_logits_max_abs_err": round(max(delta_errs), 6),
        "type_logits_max_abs_err": round(max(type_errs), 6),
        "dist_logits_max_abs_err": round(max(dist_errs), 6),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Export Mappu to ONNX (fp32/fp16/int8) for WebGPU/WASM inference.")
    p.add_argument("--ckpt", default=None, help=f"Local checkpoint or HF repo ID (default: {DEFAULT_MODEL_REPO}).")
    p.add_argument("--out-dir", required=True, help="Output directory for ONNX models and manifest.json.")
    p.add_argument(
        "--variants",
        nargs="+",
        choices=("fp32", "fp16", "int8"),
        default=["fp32", "fp16", "int8"],
        help="Precision variants to export.",
    )
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--verify", action="store_true", help="Run PyTorch vs ONNX Runtime numerical parity check.")
    args = p.parse_args()

    summary = export_mappu_onnx(
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        variants=tuple(args.variants),
        opset=args.opset,
    )
    print("[Mappu-ONNX] Export summary:", json.dumps(summary["variants"], indent=2), flush=True)

    if args.verify:
        out_root = Path(args.out_dir)
        for v in args.variants:
            v_dir = out_root / v
            if v_dir.is_dir():
                errs = verify_onnx_parity(args.ckpt, v_dir)
                print(f"[Mappu-ONNX] Parity ({v}): {json.dumps(errs)}", flush=True)


if __name__ == "__main__":
    main()
