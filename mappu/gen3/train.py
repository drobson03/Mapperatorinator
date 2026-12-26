"""Trainer for Gen-3 Full-Song Autoregressive Beat-Grid + Polar-Flow Transformer.

Supports:
  --mode pretrain : 30+ stereo `original/` shards (chunked RAM loading) with live local RQL val NLL + human-metric eval.
  --mode finetune : Local osu!lazer R/Q/L maps initialized from a pretrain checkpoint, with optional zero-init
                    BS-RoFormer `song_stems` (260d) + MuScriptor `song_topline` (768d) residual adapters.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint as grad_ckpt

from mappu.beatmap.metrics import compute_beatmap_metrics, osu_content_stack_metrics
from mappu.gen3.data import (
    DEFAULT_GEN3_LAZER_CACHE,
    DEFAULT_GEN3_SHARD_DIR,
    DEFAULT_S1_SHARD_DIR,
    DEFAULT_S2_SHARD_DIR,
    Gen3Dataset,
    LengthBucketBatchSampler,
    build_joined_gen3_shards,
    collate_gen3_batch,
    load_lazer_gen3_records,
    load_shard_chunk,
)
from mappu.gen3.model import Gen3Config, Gen3Model, compute_gen3_loss
from mappu.gen3.sampler import sample_gen3_candidates, select_best_gen3_candidate
from mappu.gen3.schema import OBJ_CIRCLE, OBJ_SLIDER
from mappu.placement.data import SONG_STEM_DIM, split_records_by_song
from mappu.placement.model import ensure_triton_libcuda_env
from mappu.rhythm.data import SONG_TOPLINE_DIM, SongFeatureStore
from mappu.rhythm.train import _update_ema


def build_gen3_optimizer(
    model: nn.Module,
    *,
    lr_muon: float = 1.5e-3,
    lr_adam: float = 3.0e-4,
    weight_decay: float = 0.01,
    adapter_lr_mult: float = 1.0,
) -> list[torch.optim.Optimizer]:
    """Muon for 2D hidden linear matrices + fused AdamW for embeddings/norms/biases/heads."""
    muon_params: list[torch.nn.Parameter] = []
    muon_adapter: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_nodecay: list[torch.nn.Parameter] = []
    adam_adapter_decay: list[torch.nn.Parameter] = []
    adam_adapter_nodecay: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_adapter = (
            adapter_lr_mult != 1.0
            and ("stems_proj" in name or "stems_gate" in name or "topline_proj" in name or "topline_gate" in name)
        )
        is_2d = p.ndim == 2
        is_emb_or_head = (
            "emb" in name
            or "head_" in name
            or "in_proj" in name
            or "pool_proj" in name
            or "cursor_proj" in name
            or "global_mlp" in name
            or "tag_proj" in name
        )
        if is_2d and not is_emb_or_head and min(p.shape) >= 64:
            (muon_adapter if is_adapter else muon_params).append(p)
        elif p.ndim >= 2 and "norm" not in name:
            (adam_adapter_decay if is_adapter else adam_decay).append(p)
        else:
            (adam_adapter_nodecay if is_adapter else adam_nodecay).append(p)

    optimizers: list[torch.optim.Optimizer] = []
    use_muon = hasattr(torch.optim, "Muon") and (len(muon_params) > 0 or len(muon_adapter) > 0)
    if use_muon:
        muon_groups = []
        if muon_params:
            muon_groups.append({"params": muon_params, "lr": lr_muon, "weight_decay": weight_decay})
        if muon_adapter:
            muon_groups.append({"params": muon_adapter, "lr": lr_muon * adapter_lr_mult, "weight_decay": weight_decay})
        optimizers.append(torch.optim.Muon(muon_groups, lr=lr_muon, weight_decay=weight_decay))
    else:
        adam_decay = muon_params + adam_decay
        adam_adapter_decay = muon_adapter + adam_adapter_decay

    adam_groups = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "lr": lr_adam, "weight_decay": weight_decay})
    if adam_nodecay:
        adam_groups.append({"params": adam_nodecay, "lr": lr_adam, "weight_decay": 0.0})
    if adam_adapter_decay:
        adam_groups.append({"params": adam_adapter_decay, "lr": lr_adam * adapter_lr_mult, "weight_decay": weight_decay})
    if adam_adapter_nodecay:
        adam_groups.append({"params": adam_adapter_nodecay, "lr": lr_adam * adapter_lr_mult, "weight_decay": 0.0})
    optimizers.append(
        torch.optim.AdamW(
            adam_groups,
            lr=lr_adam,
            betas=(0.9, 0.95),
            fused=torch.cuda.is_available(),
        )
    )
    return optimizers


def _set_lr(optimizers: list[torch.optim.Optimizer], base_lrs: list[list[float]], scale: float) -> None:
    for opt, group_bases in zip(optimizers, base_lrs):
        for g, base in zip(opt.param_groups, group_bases):
            g["lr"] = base * scale


def _cosine_lr_scale(step: int, warmup: int, total: int, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return max(1e-3, float(step + 1) / float(max(1, warmup)))
    prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def enable_grad_checkpointing(model: Gen3Model) -> None:
    """Wrap fine encoder & decoder blocks with activation checkpointing to fit full songs in <5 GB VRAM."""
    for blk in list(model.encoder.fine_pre) + list(model.encoder.fine_post):
        orig_enc_fwd = blk.forward

        def _make_enc_ckpt(fn):
            def _wrapped(x, cos, sin, slot_mask, win_block_mask=None, win_sdpa_mask=None):
                if torch.is_grad_enabled():
                    return grad_ckpt(
                        lambda _x: fn(_x, cos, sin, slot_mask, win_block_mask=win_block_mask, win_sdpa_mask=win_sdpa_mask),
                        x,
                        use_reentrant=False,
                    )
                return fn(x, cos, sin, slot_mask, win_block_mask=win_block_mask, win_sdpa_mask=win_sdpa_mask)
            return _wrapped

        blk.forward = _make_enc_ckpt(orig_enc_fwd)  # type: ignore[method-assign]

    for blk in model.dec_blocks:
        orig_fwd = blk.forward

        def _make_ckpt(fn):
            def _wrapped(x, cond, rope, rope_tables, h_beat, beat_mask, *, kv_cache=None, cross_kv=None):
                if torch.is_grad_enabled() and kv_cache is None and cross_kv is None:
                    return grad_ckpt(
                        lambda _x, _c, _hb: fn(_x, _c, rope, rope_tables, _hb, beat_mask),
                        x, cond, h_beat,
                        use_reentrant=False,
                    )
                return fn(x, cond, rope, rope_tables, h_beat, beat_mask, kv_cache=kv_cache, cross_kv=cross_kv)
            return _wrapped

        blk.forward = _make_ckpt(orig_fwd)  # type: ignore[method-assign]


def save_gen3_checkpoint(
    path: Path,
    model: Gen3Model,
    ema_model: Gen3Model | None,
    optimizers: list[torch.optim.Optimizer],
    *,
    epoch: int,
    step: int,
    best_val: float,
) -> None:
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    ema_raw = ema_model._orig_mod if (ema_model is not None and hasattr(ema_model, "_orig_mod")) else ema_model
    payload = {
        "config": raw.cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in raw.state_dict().items()},
        "ema_model": (
            {k: v.detach().cpu() for k, v in ema_raw.state_dict().items()}
            if ema_raw is not None
            else None
        ),
        "optimizers": [o.state_dict() for o in optimizers],
        "epoch": int(epoch),
        "step": int(step),
        "best_val": float(best_val),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate_gen3_val(
    model: Gen3Model,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n_batches = 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast("cpu", enabled=False)

    for batch in val_loader:
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with ctx:
            preds = model(batch_dev, cond_drop_prob=0.0, style_drop_prob=0.0)
            _, stats = compute_gen3_loss(preds, batch_dev)
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.0) + v
        n_batches += 1

    return {k: round(v / max(1, n_batches), 4) for k, v in sums.items()}


@torch.no_grad()
def evaluate_gen3_generation(
    model: Gen3Model,
    val_records: Sequence[dict[str, Any]],
    feature_store: SongFeatureStore,
    device: torch.device,
    *,
    num_songs: int = 8,
    num_candidates: int = 2,
) -> dict[str, float]:
    """Generate full songs on held-out local RQL maps and measure Blood rosu-pp SR MAE + human geometry."""
    model.eval()
    # Pick mid-high SR maps (4.5 - 6.5*) for realistic eval
    pool = [r for r in val_records if 4.3 <= float(r["target_sr"]) <= 6.8 and len(r["slot_time_ms"]) <= 9000]
    if not pool:
        pool = list(val_records)
    chosen = pool[:num_songs]

    sr_errs, obj_ratios, slider_pcts, ov1rs, jjits, junifs, s_jits = [], [], [], [], [], [], []
    for i, rec in enumerate(chosen):
        st = np.asarray(rec["slot_time_ms"], dtype=np.float32)
        bp = np.asarray(rec["beat_pos"], dtype=np.float32)
        gc_grid = np.asarray(rec["grid_cond"], dtype=np.float32)
        dig = rec.get("audio_digest", "")
        ap = rec.get("audio_path", "")
        spec = feature_store.sample_spec(dig, st, audio_path=ap)
        stems, topline = (
            feature_store.sample_features(dig, st)
            if (model.cfg.stems_dim > 0 or model.cfg.topline_dim > 0)
            else (None, None)
        )

        cands = sample_gen3_candidates(
            model,
            spec=spec,
            grid_cond=gc_grid,
            beat_pos=bp,
            slot_time_ms=st,
            global_cond=np.asarray(rec["global_cond"], dtype=np.float32),
            slider_multiplier=float(rec["slider_multiplier"]),
            stems=stems if model.cfg.stems_dim > 0 else None,
            topline=topline if model.cfg.topline_dim > 0 else None,
            mapper_id=int(rec.get("mapper_id", 0)),
            pos_tag_vec=np.asarray(rec.get("tag_vec"), dtype=np.float32) if rec.get("tag_vec") is not None else None,
            num_candidates=num_candidates,
            temperature=0.88,
            top_p=0.92,
            cfg_scale=1.2,
            apply_physics=True,
            seed=100 + i,
            device=device,
        )
        osu_kwargs = dict(
            circle_size=float(rec["circle_size"]),
            approach_rate=float(rec["approach_rate"]),
            overall_difficulty=float(rec["overall_difficulty"]),
            hp_drain_rate=float(rec["hp_drain_rate"]),
            slider_multiplier=float(rec["slider_multiplier"]),
        )
        best_osu, info, best_idx = select_best_gen3_candidate(
            cands,
            slot_time_ms=st,
            beat_pos=bp,
            redlines=rec["redlines"],
            target_sr=float(rec["target_sr"]),
            osu_kwargs=osu_kwargs,
        )
        evs = cands[best_idx]
        gt_objs = int(np.asarray(rec["is_obj"]).sum())
        if info.get("sr"):
            sr_errs.append(abs(float(info["sr"]) - float(rec["target_sr"])))
        if gt_objs > 0:
            obj_ratios.append(len(evs) / float(gt_objs))
        if evs:
            n_s = sum(1 for e in evs if e["obj_type"] == OBJ_SLIDER)
            slider_pcts.append(100.0 * n_s / float(len(evs)))
        if "ov1r_pct" in info:
            ov1rs.append(float(info["ov1r_pct"]))

        # Measure jump spacing jitter & stream turn jitter directly on generated events
        j_dists, s_angs = [], []
        for j in range(1, len(evs)):
            dt = max(1.0, float(evs[j]["time_ms"]) - float(evs[j - 1]["end_time_ms"]))
            d = math.hypot(evs[j]["x"] - evs[j - 1]["x"], evs[j]["y"] - evs[j - 1]["y"])
            if 140.0 <= dt <= 260.0 and d >= 55.0:
                j_dists.append(d)
            if j >= 2 and evs[j - 2]["obj_type"] == OBJ_CIRCLE and evs[j - 1]["obj_type"] == OBJ_CIRCLE and evs[j]["obj_type"] == OBJ_CIRCLE:
                dt1 = float(evs[j - 1]["time_ms"]) - float(evs[j - 2]["time_ms"])
                dt2 = float(evs[j]["time_ms"]) - float(evs[j - 1]["time_ms"])
                if dt1 <= 115.0 and dt2 <= 115.0:
                    v1 = (evs[j - 1]["x"] - evs[j - 2]["x"], evs[j - 1]["y"] - evs[j - 2]["y"])
                    v2 = (evs[j]["x"] - evs[j - 1]["x"], evs[j]["y"] - evs[j - 1]["y"])
                    n1, n2 = math.hypot(*v1), math.hypot(*v2)
                    if n1 > 12.0 and n2 > 12.0:
                        ca = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
                        s_angs.append(math.degrees(math.acos(ca)))
        if len(j_dists) >= 6:
            ratios = [abs(b - a) / (0.5 * (a + b)) for a, b in zip(j_dists[:-1], j_dists[1:]) if a + b > 1e-3]
            if ratios:
                jjits.append(float(np.median(ratios)))
                junifs.append(float(np.mean([r <= 0.20 for r in ratios])) * 100.0)
        if s_angs:
            s_jits.append(float(np.mean(s_angs)))

    return {
        "gen_sr_mae": round(float(np.mean(sr_errs)), 3) if sr_errs else float("nan"),
        "gen_obj_ratio": round(float(np.mean(obj_ratios)), 3) if obj_ratios else float("nan"),
        "gen_slider_pct": round(float(np.mean(slider_pcts)), 1) if slider_pcts else float("nan"),
        "gen_ov1r_pct": round(float(np.mean(ov1rs)), 1) if ov1rs else float("nan"),
        "gen_j_jit": round(float(np.mean(jjits)), 3) if jjits else float("nan"),
        "gen_j_unif_pct": round(float(np.mean(junifs)), 1) if junifs else float("nan"),
        "gen_stream_deg": round(float(np.mean(s_jits)), 1) if s_jits else float("nan"),
    }


def _load_init_weights(model: Gen3Model, init_ckpt: Path) -> None:
    ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("ema_model") or ckpt["model"]
    clean = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(clean, strict=False)
    print(f"[Gen3] Initialized from {init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)


def main() -> None:
    ensure_triton_libcuda_env()
    p = argparse.ArgumentParser(description="Train Gen-3 Full-Song Autoregressive Beat-Grid + Polar-Flow Transformer")
    p.add_argument("--mode", choices=["pretrain", "finetune"], default="pretrain")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--resume", default=None)

    # Data paths
    p.add_argument("--s1-shard-dir", default=str(DEFAULT_S1_SHARD_DIR))
    p.add_argument("--s2-shard-dir", default=str(DEFAULT_S2_SHARD_DIR))
    p.add_argument("--gen3-shard-dir", default=str(DEFAULT_GEN3_SHARD_DIR))
    p.add_argument("--num-shards", type=int, default=30)
    p.add_argument("--shards-per-chunk", type=int, default=10)
    p.add_argument("--feature-dir", default="/home/drobson03/projects/Mapperatorinator/features")
    p.add_argument("--lazer-cache", default=str(DEFAULT_GEN3_LAZER_CACHE))
    p.add_argument("--min-sr", type=float, default=2.0)
    p.add_argument("--use-stems", action="store_true")
    p.add_argument("--use-topline", action="store_true")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.0)

    # Model size
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--enc-fine-layers", type=int, default=4)
    p.add_argument("--enc-coarse-layers", type=int, default=4)
    p.add_argument("--dec-layers", type=int, default=12)
    p.add_argument("--d-inner", type=int, default=384)
    p.add_argument("--inner-layers", type=int, default=3)

    # Training schedule
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-slots", type=int, default=7200)
    p.add_argument("--max-steps", type=int, default=1536)
    p.add_argument("--lr-muon", type=float, default=1.5e-3)
    p.add_argument("--lr-adam", type=float, default=3.0e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--adapter-lr-mult", type=float, default=1.0)
    p.add_argument("--freeze-backbone", action="store_true", help="Freeze all weights except stems/topline adapters.")
    p.add_argument("--eval-zero-shot", action="store_true")
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--cond-drop", type=float, default=0.12)
    p.add_argument("--style-drop", type=float, default=0.20)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--gen-eval-every", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    # Always prepare held-out local osu!lazer RQL validation split for apples-to-apples tracking
    lazer_records = load_lazer_gen3_records(cache_path=args.lazer_cache, workers=max(1, args.workers))
    if args.min_sr > 2.0:
        lazer_records = [r for r in lazer_records if float(r["target_sr"]) >= args.min_sr]
        print(f"[Gen3] Filtered local RQL records to SR >= {args.min_sr}: {len(lazer_records):,} maps", flush=True)
    lazer_train, lazer_val = split_records_by_song(lazer_records, val_fraction=0.08, seed=args.seed)

    need_stems = bool(args.use_stems)
    need_topline = bool(args.use_topline)
    val_digests = [r["audio_digest"] for r in (lazer_records if args.mode == "finetune" else lazer_val)]
    val_audio_map = {r["audio_digest"]: r["audio_path"] for r in (lazer_records if args.mode == "finetune" else lazer_val) if r.get("audio_digest")}
    feature_store = SongFeatureStore(
        args.feature_dir,
        use_spec=True,
        use_stems=need_stems,
        use_topline=need_topline,
        preload_digests=val_digests,
        preload_audio_paths=val_audio_map,
        spec_workers=max(1, args.workers),
    )

    val_ds = Gen3Dataset(
        lazer_val,
        feature_store=feature_store,
        max_slots=args.max_slots,
        max_steps=args.max_steps,
        augment=False,
        seed=args.seed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=LengthBucketBatchSampler(lazer_val, args.batch_size, drop_last=False, seed=args.seed),
        num_workers=0,
        collate_fn=collate_gen3_batch,
    )

    shard_paths: list[Path] = []
    if args.mode == "pretrain":
        shard_paths = build_joined_gen3_shards(
            args.s1_shard_dir,
            args.s2_shard_dir,
            args.gen3_shard_dir,
            num_shards=args.num_shards,
            workers=max(1, args.workers),
        )

    cfg = Gen3Config(
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_fine_layers=args.enc_fine_layers,
        enc_coarse_layers=args.enc_coarse_layers,
        dec_layers=args.dec_layers,
        d_inner=args.d_inner,
        inner_layers=args.inner_layers,
        dropout=args.dropout,
        stems_dim=SONG_STEM_DIM if need_stems else 0,
        topline_dim=SONG_TOPLINE_DIM if need_topline else 0,
    )
    model = Gen3Model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Gen3] Model params: {n_params / 1e6:.2f}M | mode={args.mode} | device={device}", flush=True)

    if args.init_ckpt:
        _load_init_weights(model, Path(args.init_ckpt))

    if args.freeze_backbone:
        n_train = 0
        for name, p in model.named_parameters():
            keep = ("stems_proj" in name or "stems_gate" in name or "topline_proj" in name or "topline_gate" in name)
            p.requires_grad_(keep)
            if keep:
                n_train += p.numel()
        if n_train == 0:
            raise RuntimeError("--freeze-backbone requires --use-stems and/or --use-topline")
        print(f"[Gen3] Frozen backbone — training {n_train / 1e3:.1f}K adapter params only", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)

    if args.grad_checkpoint:
        enable_grad_checkpointing(model)

    ema_params = tuple(p_e for p_e, p_m in zip(ema_model.parameters(), model.parameters()) if p_m.requires_grad)
    model_params = tuple(p_m for p_m in model.parameters() if p_m.requires_grad)

    optimizers = build_gen3_optimizer(
        model,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        weight_decay=args.weight_decay,
        adapter_lr_mult=args.adapter_lr_mult,
    )
    base_lrs = [[float(g["lr"]) for g in o.param_groups] for o in optimizers]

    start_epoch = 1
    global_step = 0
    best_val = float("inf")

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()})
        if ckpt.get("ema_model") is not None:
            ema_model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ckpt["ema_model"].items()})
        for opt, st in zip(optimizers, ckpt.get("optimizers", [])):
            opt.load_state_dict(st)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("best_val", float("inf")))
        print(f"[Gen3] Resumed from {args.resume} at epoch={start_epoch}, step={global_step}, best_val={best_val:.4f}", flush=True)

    train_model: nn.Module = torch.compile(model) if (args.compile and device.type == "cuda") else model

    # Estimate total optimizer steps for cosine schedule
    est_maps_per_ep = (len(shard_paths) * 495) if args.mode == "pretrain" else len(lazer_train)
    est_steps_per_ep = max(1, est_maps_per_ep // max(1, args.batch_size * args.grad_accum))
    total_opt_steps = max(100, est_steps_per_ep * args.epochs)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if use_bf16
        else (lambda: torch.amp.autocast("cpu", enabled=False))
    )

    if args.eval_zero_shot and start_epoch == 1:
        t_z = time.time()
        val_stats0 = evaluate_gen3_val(ema_model, val_loader, device)
        gen_stats0 = evaluate_gen3_generation(ema_model, lazer_val, feature_store, device)
        row0 = {
            "epoch": 0,
            "step": 0,
            "elapsed_s": round(time.time() - t_z, 1),
            **{f"val_{k}": v for k, v in val_stats0.items()},
            **gen_stats0,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row0) + "\n")
        print(f"[Gen3] Epoch 00 (zero-shot init): {json.dumps(row0)}", flush=True)
        val_loss0 = float(val_stats0.get("loss", float("inf")))
        if math.isfinite(val_loss0) and val_loss0 < best_val:
            best_val = val_loss0

    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.time()
        train_model.train()
        ep_sums: dict[str, float] = {}
        ep_batches = 0

        if args.mode == "pretrain":
            shuffled_shards = list(shard_paths)
            random.Random(args.seed + epoch).shuffle(shuffled_shards)
            chunks = [
                shuffled_shards[i : i + args.shards_per_chunk]
                for i in range(0, len(shuffled_shards), args.shards_per_chunk)
            ]
        else:
            chunks = [None]  # type: ignore[list-item]

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        accum_count = 0

        for chunk_i, chunk in enumerate(chunks):
            if args.mode == "pretrain":
                recs, songs = load_shard_chunk(chunk)
                ds = Gen3Dataset(
                    recs,
                    song_specs=songs,
                    max_slots=args.max_slots,
                    max_steps=args.max_steps,
                    augment=True,
                    seed=args.seed + epoch * 31 + chunk_i,
                )
            else:
                ds = Gen3Dataset(
                    lazer_train,
                    feature_store=feature_store,
                    max_slots=args.max_slots,
                    max_steps=args.max_steps,
                    augment=True,
                    seed=args.seed + epoch * 31,
                )

            batch_sampler = LengthBucketBatchSampler(
                ds.records,
                args.batch_size,
                drop_last=True,
                seed=args.seed + epoch * 101 + chunk_i,
            )
            loader = DataLoader(
                ds,
                batch_sampler=batch_sampler,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
                collate_fn=collate_gen3_batch,
            )

            for batch in loader:
                batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with autocast_ctx():
                    preds = train_model(
                        batch_dev,
                        cond_drop_prob=args.cond_drop,
                        style_drop_prob=args.style_drop,
                    )
                    loss, stats = compute_gen3_loss(preds, batch_dev, label_smoothing=args.label_smoothing)
                    loss_scaled = loss / float(args.grad_accum)

                if not torch.isfinite(loss):
                    print(f"  [WARN] Non-finite loss at ep {epoch:02d} step {global_step:05d} — skipping microbatch", flush=True)
                    continue

                loss_scaled.backward()
                accum_count += 1
                ep_batches += 1
                for k, v in stats.items():
                    ep_sums[k] = ep_sums.get(k, 0.0) + v

                if accum_count >= args.grad_accum:
                    lr_scale = _cosine_lr_scale(global_step, args.warmup_steps, total_opt_steps)
                    _set_lr(optimizers, base_lrs, lr_scale)
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if torch.isfinite(gn):
                        for opt in optimizers:
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                        _update_ema(ema_params, model_params, decay=args.ema_decay)
                        global_step += 1
                    else:
                        print(f"  [WARN] Non-finite grad_norm={gn} at ep {epoch:02d} step {global_step:05d} — skipping opt step", flush=True)
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)
                    accum_count = 0

                    if global_step % 25 == 0:
                        avg_l = ep_sums["loss"] / max(1, ep_batches)
                        print(
                            f"  ep {epoch:02d} step {global_step:05d} | "
                            f"loss={avg_l:.4f} (d={ep_sums['delta']/ep_batches:.3f} "
                            f"t={ep_sums['type']/ep_batches:.3f} r={ep_sums['dist']/ep_batches:.3f} "
                            f"a={ep_sums['angle']/ep_batches:.3f} c={ep_sums['curve']/ep_batches:.3f}) | "
                            f"lr_s={lr_scale:.3f}",
                            flush=True,
                        )

            if args.mode == "pretrain":
                del recs, songs, ds, loader

        if accum_count > 0:
            lr_scale = _cosine_lr_scale(global_step, args.warmup_steps, total_opt_steps)
            _set_lr(optimizers, base_lrs, lr_scale)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gn):
                for opt in optimizers:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                _update_ema(ema_params, model_params, decay=args.ema_decay)
                global_step += 1
            else:
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)

        train_avg = {f"train_{k}": round(v / max(1, ep_batches), 4) for k, v in ep_sums.items()}
        val_stats = evaluate_gen3_val(ema_model, val_loader, device)
        val_loss = float(val_stats.get("loss", float("inf")))

        gen_stats: dict[str, float] = {}
        if args.gen_eval_every > 0 and (epoch % args.gen_eval_every == 0 or epoch == args.epochs):
            gen_stats = evaluate_gen3_generation(ema_model, lazer_val, feature_store, device)

        elapsed = round(time.time() - t_ep, 1)
        row = {
            "epoch": epoch,
            "step": global_step,
            "elapsed_s": elapsed,
            **train_avg,
            **{f"val_{k}": v for k, v in val_stats.items()},
            **gen_stats,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[Gen3] Epoch {epoch:02d}/{args.epochs} ({elapsed}s): {json.dumps(row)}", flush=True)

        save_gen3_checkpoint(
            out_dir / "latest.pt", model, ema_model, optimizers,
            epoch=epoch, step=global_step, best_val=min(best_val, val_loss),
        )
        if val_loss < best_val:
            best_val = val_loss
            save_gen3_checkpoint(
                out_dir / "best.pt", model, ema_model, optimizers,
                epoch=epoch, step=global_step, best_val=best_val,
            )


if __name__ == "__main__":
    main()
