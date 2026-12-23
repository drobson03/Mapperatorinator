"""Hyper-optimized Training CLI for Stage 1: Full-Song Beat-Grid Rhythm Conformer (Exact NLL)."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.optim import AdamW, Muon

from mapperatorinator.placement.data import SONG_STEM_DIM, split_records_by_song
from mapperatorinator.placement.model import ensure_triton_libcuda_env
from mapperatorinator.placement.styles import DEFAULT_NEG_TAGS, DEFAULT_POS_TAGS, MAPPER_VOCAB_SIZE, TAG_DIM
from mapperatorinator.rhythm.audio_spec import AUDIO_SPEC_DIM
from mapperatorinator.rhythm.data import (
    SONG_TOPLINE_DIM,
    PackedRhythmBatcher,
    SongFeatureStore,
    load_lazer_rhythm_records,
)
from mapperatorinator.rhythm.grid import TOK_CIRCLE, TOK_SLIDER_HEAD, TOK_SPINNER, grid_to_osu_text
from mapperatorinator.rhythm.loss import RhythmLossWeights, compute_rhythm_loss
from mapperatorinator.rhythm.model import RhythmConformer, RhythmConformerConfig
from mapperatorinator.rhythm.sampler import sample_rhythm_batch
from mapperatorinator.training.optim import MuonWithAdamW


@torch.no_grad()
def _update_ema(ema_params: list[torch.Tensor], model_params: list[torch.Tensor], decay: float) -> None:
    torch._foreach_lerp_(ema_params, model_params, 1.0 - float(decay))


def build_rhythm_optimizer(
    model: RhythmConformer,
    *,
    optim_name: str = "muon",
    lr: float = 3e-4,
    muon_lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    use_cuda: bool = True,
) -> torch.optim.Optimizer:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    fused_kw = {"fused": True} if use_cuda else {}

    if optim_name == "adamw":
        decay_p = [p for n, p in named if p.ndim >= 2 and "norm" not in n.lower()]
        nodecay_p = [p for n, p in named if not (p.ndim >= 2 and "norm" not in n.lower())]
        return AdamW(
            [{"params": decay_p, "weight_decay": weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=lr,
            betas=(0.9, 0.95),
            **fused_kw,
        )

    if optim_name == "muon":
        muon_p = [p for n, p in named if p.ndim == 2 and n.startswith("blocks.") and "adaLN" not in n]
        muon_ids = {id(p) for p in muon_p}
        adam_decay = [p for n, p in named if id(p) not in muon_ids and p.ndim >= 2 and "norm" not in n.lower()]
        adam_nodecay = [p for n, p in named if id(p) not in muon_ids and not (p.ndim >= 2 and "norm" not in n.lower())]
        return MuonWithAdamW(
            Muon(muon_p, lr=muon_lr, weight_decay=weight_decay, momentum=0.95, nesterov=True, ns_steps=5),
            AdamW(
                [{"params": adam_decay, "weight_decay": weight_decay}, {"params": adam_nodecay, "weight_decay": 0.0}],
                lr=lr,
                betas=(0.9, 0.95),
                **fused_kw,
            ),
        )
    raise ValueError(f"Unknown optimizer {optim_name!r}")


def save_rhythm_checkpoint(
    path: str | Path,
    model: RhythmConformer,
    ema_model: RhythmConformer | None,
    *,
    step: int,
    epoch: int,
    val_metrics: dict[str, float] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    payload = {
        "cfg": raw.cfg.to_dict(),
        "model": raw.state_dict(),
        "ema": ema_model.state_dict() if ema_model is not None else raw.state_dict(),
        "step": int(step),
        "epoch": int(epoch),
        "val_metrics": val_metrics or {},
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_rhythm_checkpoint(path: str | Path, *, device: str | torch.device = "cuda", use_ema: bool = True) -> RhythmConformer:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = RhythmConformerConfig.from_dict(ckpt["cfg"])
    model = RhythmConformer(cfg)
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def evaluate_rhythm_val(
    model: RhythmConformer,
    val_batcher: PackedRhythmBatcher,
    device: torch.device,
    weights: RhythmLossWeights,
    *,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Evaluate exact NLL at 50% mask (infilling) and 100% mask (from-scratch generation)."""
    model.eval()
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    def _run(p_mask: float) -> dict[str, float]:
        gen = torch.Generator(device=device).manual_seed(12345)
        sums: dict[str, float] = {}
        tot_toks = 0
        for batch in val_batcher.iter_batches(seed=0, use_flex_mask=(device.type == "cuda")):
            n_real = int(batch.pop("n_real_tokens", 1))
            batch.pop("n_real_songs", None)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                _l, m = compute_rhythm_loss(
                    model, batch, weights, deterministic_p=p_mask, generator=gen, disable_cfg_drop=True
                )
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + v * n_real
            tot_toks += n_real
        return {k: v / max(1, tot_toks) for k, v in sums.items()}

    m50 = _run(0.50)
    m100 = _run(1.00)
    return {
        "loss": m50["loss"],
        "val_nll_50": m50["nll"],
        "val_nll_100": m100["nll"],
        "val_f1_50": m50["act_f1"],
        "val_f1_100": m100["act_f1"],
        "val_nc": m50["loss_nc"],
        "val_sv": m50["loss_sv"],
    }


@torch.no_grad()
def evaluate_rhythm_generation(
    model: RhythmConformer,
    val_recs: list[dict],
    store: SongFeatureStore,
    device: torch.device,
    *,
    max_maps: int = 8,
    max_slots: int = 8192,
) -> dict[str, float]:
    """Generate full-song rhythms from 100% MASK on unseen val maps and check density / slider ratio."""
    model.eval()
    rng = np.random.default_rng(7)
    elig = [r for r in val_recs if 500 <= len(r["tokens"]) <= max_slots]
    if not elig:
        return {}
    picks = rng.choice(len(elig), size=min(max_maps, len(elig)), replace=False)

    obj_ratios = []
    nps_errs = []
    sl_ratio_errs = []
    for idx in picks:
        rec = elig[int(idx)]
        slot_t = rec["slot_time_ms"]
        spec = store.sample_spec(rec.get("audio_digest", ""), slot_t, audio_path=rec.get("audio_path", "")) if store.use_spec else None
        stems, topline = store.sample_features(rec["audio_digest"], slot_t)
        toks_gen, nc_gen, sv_gen = sample_rhythm_batch(
            model,
            rec["beat_pos"],
            rec["subdiv"],
            rec["grid_cond"],
            rec["global_cond"],
            audio_spec=spec,
            audio_stems=stems,
            audio_topline=topline,
            num_candidates=1,
            num_steps=20,
            temperature=0.90,
            cfg_scale=1.60,
            device=device,
            seed=42,
        )
        gt = rec["tokens"]
        gen = toks_gen[0]
        dur_s = max(1.0, float(slot_t[-1] - slot_t[0]) / 1000.0)
        gt_objs = int(((gt == TOK_CIRCLE) | (gt == TOK_SLIDER_HEAD) | (gt == TOK_SPINNER)).sum())
        _osu, gen_objs = grid_to_osu_text(
            gen, nc_gen[0], sv_gen[0], slot_t, rec["beat_pos"], rec["redlines"],
            slider_multiplier=rec["slider_multiplier"],
        )
        gt_sl = float((gt == TOK_SLIDER_HEAD).sum()) / max(1, gt_objs)
        gen_sl = float((gen == TOK_SLIDER_HEAD).sum()) / max(1, int(((gen == TOK_CIRCLE) | (gen == TOK_SLIDER_HEAD)).sum()))
        obj_ratios.append(float(gen_objs) / max(1, gt_objs))
        nps_errs.append(abs(gen_objs - gt_objs) / dur_s)
        sl_ratio_errs.append(abs(gen_sl - gt_sl))

    return {
        "e2e_obj_ratio": float(np.mean(obj_ratios)),
        "e2e_nps_mae": float(np.mean(nps_errs)),
        "e2e_slider_ratio_mae": float(np.mean(sl_ratio_errs)),
    }


def train_rhythm_conformer(args: argparse.Namespace) -> Path:
    ensure_triton_libcuda_env()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    records = load_lazer_rhythm_records(args.lazer, min_slots=args.min_slots, num_workers=args.parse_workers)
    train_recs, val_recs = split_records_by_song(records, val_fraction=args.val_fraction, seed=args.seed)

    all_digests = [r["audio_digest"] for r in records if r.get("audio_digest")]
    audio_map = {r["audio_digest"]: r["audio_path"] for r in records if r.get("audio_digest") and r.get("audio_path")}
    use_spec = bool(getattr(args, "use_spec", False))
    use_stems = bool(getattr(args, "use_stems", True))

    init_ckpt_data = None
    if getattr(args, "init_ckpt", None):
        init_ckpt_data = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=False)
        init_cfg = RhythmConformerConfig.from_dict(init_ckpt_data["cfg"])
        if init_cfg.spec_dim > 0:
            use_spec = True

    store = SongFeatureStore(
        args.feature_dir,
        use_spec=use_spec,
        use_stems=use_stems,
        use_topline=args.use_topline,
        preload_digests=all_digests if args.preload_features else None,
        preload_audio_paths=audio_map if use_spec else None,
        spec_workers=max(1, min(6, int(args.parse_workers))),
    )
    print(
        f"Loaded {len(records)} beat-grid maps ({len(train_recs)} train / {len(val_recs)} val, "
        f"spec={store.use_spec}, stems={store.use_stems}, topline={store.use_topline}) in {time.time() - t0:.1f}s",
        flush=True,
    )

    train_batcher = PackedRhythmBatcher(
        train_recs,
        store,
        pack_tokens=args.pack_tokens,
        max_slots=args.max_slots,
        max_docs_per_pack=args.max_docs_per_pack,
        augment=True,
        device=device,
    )
    val_batcher = PackedRhythmBatcher(
        val_recs,
        store,
        pack_tokens=args.pack_tokens,
        max_slots=args.max_slots,
        max_docs_per_pack=args.max_docs_per_pack,
        augment=False,
        device=device,
    )
    micros_per_epoch = train_batcher.num_packs_approx()

    if init_ckpt_data is not None:
        base_cfg = RhythmConformerConfig.from_dict(init_ckpt_data["cfg"])
        cfg = RhythmConformerConfig(
            d_model=base_cfg.d_model,
            n_layers=base_cfg.n_layers,
            n_heads=base_cfg.n_heads,
            mlp_ratio=base_cfg.mlp_ratio,
            conv_kernel=base_cfg.conv_kernel,
            dropout=args.dropout,
            spec_dim=AUDIO_SPEC_DIM if store.use_spec else base_cfg.spec_dim,
            stems_dim=SONG_STEM_DIM if store.use_stems else 0,
            topline_dim=SONG_TOPLINE_DIM if store.use_topline else 0,
            mapper_vocab_size=base_cfg.mapper_vocab_size,
            tag_dim=base_cfg.tag_dim,
            rope_theta=base_cfg.rope_theta,
            beat_rope_scale=base_cfg.beat_rope_scale,
        )
        raw_model = RhythmConformer(cfg).to(device)
        src_state = init_ckpt_data.get("ema") or init_ckpt_data["model"]
        missing, unexpected = raw_model.load_state_dict(src_state, strict=False)
        print(
            f"Initialized from {args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )
    else:
        cfg = RhythmConformerConfig(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            mlp_ratio=args.mlp_ratio,
            conv_kernel=args.conv_kernel,
            dropout=args.dropout,
            spec_dim=AUDIO_SPEC_DIM if store.use_spec else 0,
            stems_dim=SONG_STEM_DIM if store.use_stems else 0,
            topline_dim=SONG_TOPLINE_DIM if store.use_topline else 0,
            mapper_vocab_size=MAPPER_VOCAB_SIZE if args.use_style_cond else 0,
            tag_dim=TAG_DIM if args.use_style_cond else 0,
        )
        raw_model = RhythmConformer(cfg).to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    raw_params = list(raw_model.parameters())
    ema_params = list(ema_model.parameters())

    use_compile = bool(args.compile and device.type == "cuda")
    model = torch.compile(raw_model) if use_compile else raw_model
    eval_ema_model = torch.compile(ema_model) if use_compile else ema_model

    optimizer = build_rhythm_optimizer(
        raw_model,
        optim_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        use_cuda=(device.type == "cuda"),
    )

    steps_per_epoch = max(1, int(math.ceil(micros_per_epoch / float(args.grad_acc))))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    loss_weights = RhythmLossWeights(
        nc_weight=args.w_nc,
        sv_weight=args.w_sv,
        cfg_drop_prob=args.cfg_drop_prob,
        style_drop_prob=args.style_drop_prob,
    )

    print(
        f"RhythmConformer: {raw_model.param_count() / 1e6:.2f}M params "
        f"(d={cfg.d_model}, L={cfg.n_layers}, H={cfg.n_heads}, k={cfg.conv_kernel}, "
        f"spec={cfg.spec_dim}, stems={cfg.stems_dim}, topline={cfg.topline_dim}) | "
        f"optim={args.optimizer} T={args.pack_tokens} (~{micros_per_epoch} packs/ep, ga={args.grad_acc}) "
        f"compile={use_compile} on {device}",
        flush=True,
    )

    amp_enabled = bool(not args.fp32 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    best_val = float("inf")
    best_path = out_dir / "best.pt"
    latest_path = out_dir / "latest.pt"
    history: list[dict] = []
    global_step = 0
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.perf_counter()
        ep_loss = ep_nll = ep_f1 = 0.0
        ep_batches = ep_real_tokens = micro = 0

        for batch in train_batcher.iter_batches(seed=args.seed + epoch, use_flex_mask=(device.type == "cuda")):
            n_real = int(batch.pop("n_real_tokens", 0))
            batch.pop("n_real_songs", None)
            ep_real_tokens += n_real

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                loss, metrics = compute_rhythm_loss(model, batch, loss_weights)
                (loss / float(args.grad_acc)).backward()
            micro += 1
            ep_loss += metrics["loss"]
            ep_nll += metrics["nll"]
            ep_f1 += metrics["act_f1"]
            ep_batches += 1

            if micro >= args.grad_acc:
                torch.nn.utils.clip_grad_norm_(raw_params, args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                _update_ema(ema_params, raw_params, min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))
                micro = 0

        if micro > 0:
            torch.nn.utils.clip_grad_norm_(raw_params, args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            _update_ema(ema_params, raw_params, min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_dt = time.perf_counter() - ep_t0
        tok_s = ep_real_tokens / max(1e-3, ep_dt)

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            val_m = evaluate_rhythm_val(eval_ema_model, val_batcher, device, loss_weights, use_bf16=not args.fp32)
            e2e_m: dict[str, float] = {}
            if args.e2e_every > 0 and (epoch % args.e2e_every == 0 or epoch == args.epochs):
                e2e_m = evaluate_rhythm_generation(ema_model, val_recs, store, device, max_maps=args.e2e_maps, max_slots=args.max_slots)

            elapsed = time.time() - train_start
            lr_now = scheduler.get_last_lr()[-1]
            line = (
                f"ep {epoch:3d}/{args.epochs} step {global_step:5d} lr {lr_now:.2e} "
                f"({ep_dt:.1f}s/ep, {tok_s/1e3:.0f}k slots/s) "
                f"tr_nll {ep_nll/max(1,ep_batches):.4f} (f1={ep_f1/max(1,ep_batches):.3f}) | "
                f"val_nll50 {val_m['val_nll_50']:.4f} nll100 {val_m['val_nll_100']:.4f} "
                f"f1_50={val_m['val_f1_50']:.3f} f1_100={val_m['val_f1_100']:.3f} [{elapsed:.0f}s]"
            )
            if e2e_m:
                line += (
                    f" | gen obj_ratio={e2e_m['e2e_obj_ratio']:.2f} "
                    f"nps_mae={e2e_m['e2e_nps_mae']:.2f} sl_mae={e2e_m['e2e_slider_ratio_mae']:.2f}"
                )
            print(line, flush=True)

            history.append({"epoch": epoch, "step": global_step, "ep_sec": round(ep_dt, 2), **val_m, **e2e_m})
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))
            save_rhythm_checkpoint(latest_path, raw_model, ema_model, step=global_step, epoch=epoch, val_metrics={**val_m, **e2e_m})
            if val_m["val_nll_100"] < best_val:
                best_val = val_m["val_nll_100"]
                save_rhythm_checkpoint(best_path, raw_model, ema_model, step=global_step, epoch=epoch, val_metrics={**val_m, **e2e_m})

    print(f"Done. Best val_nll_100: {best_val:.4f} -> {best_path}", flush=True)
    return best_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Stage 1 Full-Song Beat-Grid Rhythm Conformer")
    p.add_argument("--lazer", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--feature-dir", required=True)
    p.add_argument("--init-ckpt", default=None, help="Optional pretrained RhythmConformer checkpoint for fine-tuning")
    p.add_argument("--use-spec", action="store_true", help="Condition on 128d stereo HPSS-Mel + Onset Flux")
    p.add_argument("--use-stems", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-topline", action="store_true", help="Also condition on cached MuScriptor song_topline (768d)")
    p.add_argument("--preload-features", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--conv-kernel", type=int, default=15)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--use-style-cond", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-slots", type=int, default=8192)
    p.add_argument("--min-slots", type=int, default=128)
    p.add_argument("--pack-tokens", type=int, default=16384)
    p.add_argument("--max-docs-per-pack", type=int, default=16)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--grad-acc", type=int, default=4)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--w-nc", type=float, default=0.25)
    p.add_argument("--w-sv", type=float, default=0.20)
    p.add_argument("--cfg-drop-prob", type=float, default=0.15)
    p.add_argument("--style-drop-prob", type=float, default=0.25)
    p.add_argument("--val-fraction", type=float, default=0.08)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--e2e-every", type=int, default=5)
    p.add_argument("--e2e-maps", type=int, default=8)
    p.add_argument("--parse-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    train_rhythm_conformer(build_arg_parser().parse_args())
