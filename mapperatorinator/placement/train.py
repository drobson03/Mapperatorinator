"""Hyper-optimized Training & Evaluation CLI for Stage 2: Full-Song Bidirectional 2D Placement DiT v2.

Speed optimizations enabled by default on CUDA:
- Fixed-shape sequence packing `(1, T_pack)` with >98% token fill + `flex_attention` block-diagonal mask
  (0% wasted cross-song FLOPs, single static tensor shape -> zero `torch.compile` recompilations).
- `torch.compile` Triton kernel fusion (auto-configures `TRITON_LIBCUDA_PATH` on NixOS).
- `MuonWithAdamW` (Muon for 2D DiT hidden matrices + `AdamW(fused=True)` for embeddings/AdaLN/norms).
- Fused `torch._foreach_lerp_` EMA update and vectorized on-GPU H/V flip augmentation.
"""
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
from torch.utils.data import DataLoader

from mapperatorinator.placement.data import (
    SONG_STEM_DIM,
    PlacementDataset,
    collate_placement_batch,
    load_lazer_records,
    split_records_by_song,
)
from mapperatorinator.placement.loss import PlacementLossWeights, compute_placement_loss
from mapperatorinator.placement.model import PlacementDiT, PlacementDiTConfig, ensure_triton_libcuda_env
from mapperatorinator.placement.packed import PackedPlacementBatcher
from mapperatorinator.placement.sampler import audit_placement_prediction, sample_best_placement
from mapperatorinator.placement.schema import extract_placement_beatmap
from mapperatorinator.placement.styles import DEFAULT_NEG_TAGS, DEFAULT_POS_TAGS, MAPPER_VOCAB_SIZE, TAG_DIM
from mapperatorinator.training.optim import MuonWithAdamW


@torch.no_grad()
def _update_ema(ema_params: list[torch.Tensor], model_params: list[torch.Tensor], decay: float) -> None:
    """Single fused CUDA foreach lerp across all parameters."""
    torch._foreach_lerp_(ema_params, model_params, 1.0 - float(decay))


def build_placement_optimizer(
    model: PlacementDiT,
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
            [
                {"params": decay_p, "weight_decay": weight_decay},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
            **fused_kw,
        )

    if optim_name == "muon":
        # Use Muon strictly for 2D hidden attention/FFN matrices inside DiT blocks; fused AdamW for the rest
        muon_p = [
            p for n, p in named
            if p.ndim == 2 and n.startswith("blocks.") and "adaLN" not in n
        ]
        muon_ids = {id(p) for p in muon_p}
        adam_decay = [p for n, p in named if id(p) not in muon_ids and p.ndim >= 2 and "norm" not in n.lower()]
        adam_nodecay = [p for n, p in named if id(p) not in muon_ids and not (p.ndim >= 2 and "norm" not in n.lower())]
        return MuonWithAdamW(
            Muon(muon_p, lr=muon_lr, weight_decay=weight_decay, momentum=0.95, nesterov=True, ns_steps=5),
            AdamW(
                [
                    {"params": adam_decay, "weight_decay": weight_decay},
                    {"params": adam_nodecay, "weight_decay": 0.0},
                ],
                lr=lr,
                betas=(0.9, 0.95),
                **fused_kw,
            ),
        )

    raise ValueError(f"Unknown optimizer {optim_name!r} (expected 'muon' or 'adamw')")


def save_placement_checkpoint(
    path: str | Path,
    model: PlacementDiT,
    ema_model: PlacementDiT | None,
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


def load_placement_checkpoint(path: str | Path, *, device: str | torch.device = "cuda", use_ema: bool = True) -> PlacementDiT:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = PlacementDiTConfig.from_dict(ckpt["cfg"])
    model = PlacementDiT(cfg)
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def evaluate_val_loss(
    model: PlacementDiT,
    val_loader: DataLoader,
    device: torch.device,
    weights: PlacementLossWeights,
    *,
    use_bf16: bool = True,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    count = 0
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    gen = torch.Generator(device=device).manual_seed(12345)

    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        bsz = batch["target"].shape[0]
        t = torch.linspace(0.15, 0.85, bsz, device=device)
        noise = torch.randn(batch["target"].shape, generator=gen, device=device, dtype=batch["target"].dtype)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _loss, metrics = compute_placement_loss(
                model,
                batch,
                weights,
                deterministic_t=t,
                noise=noise,
                disable_cfg_drop=True,
            )
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v * bsz
        count += bsz

    return {k: v / max(1, count) for k, v in sums.items()}


@torch.no_grad()
def evaluate_end_to_end_maps(
    model: PlacementDiT,
    val_records: list[dict],
    device: torch.device,
    *,
    max_maps: int = 12,
    num_candidates: int = 4,
    num_steps: int = 25,
    cfg_scale: float = 1.75,
) -> dict[str, float]:
    """Sample full-song placements on held-out val maps and score exact rosu-pp SR & playability."""
    model.eval()
    rng = np.random.default_rng(7)
    eligible = [r for r in val_records if 150 <= len(r["obj_type"]) <= 1800 and Path(r["beatmap_path"]).is_file()]
    if not eligible:
        return {}
    pick_idx = rng.choice(len(eligible), size=min(max_maps, len(eligible)), replace=False)

    sr_errs = []
    human_teleports = []
    model_teleports = []
    model_cross = []
    model_snaps = []
    model_ov = []
    human_ov = []
    model_sloppy = []
    human_sloppy = []
    model_jitter = []
    human_jitter = []

    use_style_cfg = bool(getattr(model.cfg, "tag_dim", 0) > 0)
    for idx in pick_idx:
        rec = eligible[int(idx)]
        bm_path = Path(rec["beatmap_path"])
        osu_text = bm_path.read_text(encoding="utf-8", errors="replace")
        pm = extract_placement_beatmap(
            bm_path,
            target_sr=rec["target_sr"],
            aim_sr=rec["aim_sr"],
            speed_sr=rec["speed_sr"],
            beatmap_id=rec["beatmap_id"],
            beatmap_set_id=rec["beatmap_set_id"],
            audio_path=rec["audio_path"],
            beatmap_path=rec["beatmap_path"],
        )
        if pm is None:
            continue
        hum_aud = audit_placement_prediction(pm.target, pm, osu_text=osu_text, target_sr=pm.target_sr)
        stems = rec.get("audio_stems") if (model.cfg.audio_dim > 0 and rec.get("has_audio", False)) else None
        _pred, _gen_osu, mod_aud, _all = sample_best_placement(
            model,
            pm,
            osu_text,
            num_candidates=num_candidates,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            target_sr=pm.target_sr,
            audio_stems=stems,
            pos_tags=DEFAULT_POS_TAGS if use_style_cfg else None,
            neg_tags=DEFAULT_NEG_TAGS if use_style_cfg else None,
            device=device,
            seed=42,
        )
        if mod_aud.stars > 0:
            sr_errs.append(abs(mod_aud.stars - pm.target_sr))
        human_teleports.append(hum_aud.teleports)
        model_teleports.append(mod_aud.teleports)
        model_cross.append(mod_aud.cross_screen_jumps)
        model_snaps.append(mod_aud.fast_180_snaps)
        model_ov.append(mod_aud.overlap_1r_pct)
        human_ov.append(hum_aud.overlap_1r_pct)
        model_sloppy.append(mod_aud.sloppy_stacks)
        human_sloppy.append(hum_aud.sloppy_stacks)
        if mod_aud.stream_jitter_deg > 0:
            model_jitter.append(mod_aud.stream_jitter_deg)
        if hum_aud.stream_jitter_deg > 0:
            human_jitter.append(hum_aud.stream_jitter_deg)

    if not sr_errs:
        return {}
    return {
        "e2e_n": float(len(sr_errs)),
        "e2e_sr_mae": float(np.mean(sr_errs)),
        "e2e_teleports": float(np.mean(model_teleports)),
        "e2e_human_teleports": float(np.mean(human_teleports)),
        "e2e_cross_screen": float(np.mean(model_cross)),
        "e2e_fast_180": float(np.mean(model_snaps)),
        "e2e_ov1r_pct": float(np.mean(model_ov)),
        "e2e_human_ov1r_pct": float(np.mean(human_ov)),
        "e2e_sloppy_stacks": float(np.mean(model_sloppy)),
        "e2e_human_sloppy_stacks": float(np.mean(human_sloppy)),
        "e2e_stream_jitter_deg": float(np.mean(model_jitter)) if model_jitter else 0.0,
        "e2e_human_stream_jitter_deg": float(np.mean(human_jitter)) if human_jitter else 0.0,
    }


def train_placement_dit(args: argparse.Namespace) -> Path:
    ensure_triton_libcuda_env()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_dir = args.feature_dir if args.use_song_stems else None
    t0 = time.time()
    records = load_lazer_records(
        args.lazer,
        min_objects=args.min_objects,
        feature_dir=feature_dir,
        num_workers=args.parse_workers,
    )
    train_recs, val_recs = split_records_by_song(records, val_fraction=args.val_fraction, seed=args.seed)
    n_audio = sum(1 for r in records if r.get("has_audio", False))
    n_tagged = sum(1 for r in records if float(np.abs(r.get("tag_vec", 0)).sum()) > 1e-4)
    print(
        f"Loaded {len(records)} maps ({len(train_recs)} train / {len(val_recs)} val, "
        f"{n_audio} with song_stems, {n_tagged} with tags) in {time.time() - t0:.1f}s",
        flush=True,
    )

    use_packed = bool(args.packed and device.type == "cuda")
    packed_batcher = None
    train_loader = None
    if use_packed:
        packed_batcher = PackedPlacementBatcher(
            train_recs,
            pack_tokens=args.pack_tokens,
            max_seq_len=args.max_seq_len,
            max_docs_per_pack=args.max_docs_per_pack,
            augment=True,
            use_audio=args.use_song_stems,
            device=device,
        )
        micros_per_epoch = packed_batcher.num_packs_approx()
    else:
        train_ds = PlacementDataset(
            train_recs,
            max_seq_len=args.max_seq_len,
            augment=True,
            use_audio=args.use_song_stems,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_placement_batch,
            drop_last=True,
        )
        micros_per_epoch = len(train_loader)

    val_ds = PlacementDataset(
        val_recs,
        max_seq_len=args.max_seq_len,
        augment=False,
        use_audio=args.use_song_stems,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(4, args.batch_size),
        shuffle=False,
        num_workers=min(2, args.num_workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_placement_batch,
    )

    cfg = PlacementDiTConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        audio_dim=SONG_STEM_DIM if args.use_song_stems else 0,
        coord_freq_dim=args.coord_freq_dim,
        mapper_vocab_size=MAPPER_VOCAB_SIZE if args.use_style_cond else 0,
        tag_dim=TAG_DIM if args.use_style_cond else 0,
    )
    raw_model = PlacementDiT(cfg).to(device)
    if args.init_ckpt:
        init_ck = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=False)
        init_state = init_ck.get("ema") or init_ck["model"]
        missing, unexpected = raw_model.load_state_dict(init_state, strict=False)
        print(
            f"Initialized weights from {args.init_ckpt} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )
    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    raw_params = list(raw_model.parameters())
    ema_params = list(ema_model.parameters())

    use_compile = bool(args.compile and device.type == "cuda")
    model = torch.compile(raw_model) if use_compile else raw_model

    optimizer = build_placement_optimizer(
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
    loss_weights = PlacementLossWeights(
        slider_vel=args.w_slider,
        jump_vec=args.w_jump,
        bounds=args.w_bounds,
        curve_len=args.w_curve,
        stream_flow=args.w_flow,
        stream_space=args.w_stream_space,
        direct_stack=args.w_stack,
        cfg_drop_prob=args.cfg_drop_prob,
        style_drop_prob=args.style_drop_prob,
    )

    print(
        f"PlacementDiT: {raw_model.param_count() / 1e6:.2f}M params "
        f"(d={cfg.d_model}, L={cfg.n_layers}, H={cfg.n_heads}, audio={cfg.audio_dim}, "
        f"fourier={cfg.coord_freq_dim}, style={args.use_style_cond}) | "
        f"optim={args.optimizer} packed={use_packed} (T={args.pack_tokens}, ~{micros_per_epoch} packs/ep, ga={args.grad_acc}) "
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
        ep_loss = 0.0
        ep_head = 0.0
        ep_slider = 0.0
        ep_jump = 0.0
        ep_batches = 0
        ep_real_tokens = 0
        micro = 0

        if use_packed and packed_batcher is not None:
            batch_iter = packed_batcher.iter_batches(seed=args.seed + epoch, use_flex_mask=True)
        else:
            assert train_loader is not None
            batch_iter = (
                {k: v.to(device, non_blocking=True) for k, v in b.items()}
                for b in train_loader
            )

        for batch in batch_iter:
            n_real = int(batch.pop("n_real_tokens", 0)) if "n_real_tokens" in batch else int(batch["mask"].sum().item())
            batch.pop("n_real_songs", None)
            ep_real_tokens += n_real

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                loss, metrics = compute_placement_loss(model, batch, loss_weights)
                scaled_loss = loss / float(args.grad_acc)
            scaled_loss.backward()
            micro += 1
            ep_loss += metrics["loss"]
            ep_head += metrics["loss_head"]
            ep_slider += metrics["loss_slider"]
            ep_jump += metrics["loss_jump"]
            ep_batches += 1

            if micro >= args.grad_acc:
                torch.nn.utils.clip_grad_norm_(raw_params, args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                ema_decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                _update_ema(ema_params, raw_params, ema_decay)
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
            val_m = evaluate_val_loss(ema_model, val_loader, device, loss_weights, use_bf16=not args.fp32)
            e2e_m: dict[str, float] = {}
            if args.e2e_every > 0 and (epoch % args.e2e_every == 0 or epoch == args.epochs):
                e2e_m = evaluate_end_to_end_maps(
                    ema_model,
                    val_recs,
                    device,
                    max_maps=args.e2e_maps,
                    num_candidates=args.e2e_candidates,
                )

            elapsed = time.time() - train_start
            lr_now = scheduler.get_last_lr()[-1]
            tr_l = ep_loss / max(1, ep_batches)
            tr_h = ep_head / max(1, ep_batches)
            tr_s = ep_slider / max(1, ep_batches)
            tr_j = ep_jump / max(1, ep_batches)
            line = (
                f"ep {epoch:3d}/{args.epochs} step {global_step:5d} lr {lr_now:.2e} "
                f"({ep_dt:.1f}s/ep, {tok_s/1e3:.0f}k tok/s) "
                f"tr {tr_l:.4f} (h={tr_h:.3f} s={tr_s:.3f} j={tr_j:.3f}) | "
                f"val {val_m['loss']:.4f} (h={val_m['loss_head']:.3f} s={val_m['loss_slider']:.3f} "
                f"j={val_m['loss_jump']:.3f} fl={val_m['loss_flow']:.3f} st={val_m['loss_stack']:.3f}) [{elapsed:.0f}s]"
            )
            if e2e_m:
                line += (
                    f" | e2e SR_MAE={e2e_m['e2e_sr_mae']:.2f}* "
                    f"tp={e2e_m['e2e_teleports']:.2f} (hum {e2e_m['e2e_human_teleports']:.2f}) "
                    f"xscr={e2e_m['e2e_cross_screen']:.2f} 180={e2e_m['e2e_fast_180']:.2f} "
                    f"slop={e2e_m['e2e_sloppy_stacks']:.1f} (hum {e2e_m['e2e_human_sloppy_stacks']:.1f}) "
                    f"jit={e2e_m['e2e_stream_jitter_deg']:.1f}deg (hum {e2e_m['e2e_human_stream_jitter_deg']:.1f}deg)"
                )
            print(line, flush=True)

            rec_entry = {
                "epoch": epoch,
                "step": global_step,
                "ep_sec": round(ep_dt, 2),
                "tok_per_sec": round(tok_s, 1),
                "train_loss": tr_l,
                **val_m,
                **e2e_m,
            }
            history.append(rec_entry)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

            save_placement_checkpoint(latest_path, raw_model, ema_model, step=global_step, epoch=epoch, val_metrics={**val_m, **e2e_m})
            if val_m["loss"] < best_val:
                best_val = val_m["loss"]
                save_placement_checkpoint(best_path, raw_model, ema_model, step=global_step, epoch=epoch, val_metrics={**val_m, **e2e_m})

    print(f"Done. Best val loss: {best_val:.4f} -> {best_path}", flush=True)
    return best_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Stage 2 Full-Song Bidirectional 2D Placement DiT v2")
    p.add_argument("--lazer", required=True, help="Path to osu!lazer dir or pre-indexed MMRS cache dir")
    p.add_argument("--output-dir", required=True, help="Directory for checkpoints and training logs")
    p.add_argument("--init-ckpt", default=None, help="Optional pretrained checkpoint to fine-tune from (allows adding song_stems)")
    p.add_argument("--feature-dir", default=None, help="Optional cached song_stems feature directory")
    p.add_argument("--use-song-stems", action="store_true", help="Condition Placement DiT on cached BS-RoFormer song_stems")
    p.add_argument("--coord-freq-dim", type=int, default=64, help="Sinusoidal Fourier dims per coord channel (0=linear)")
    p.add_argument("--use-style-cond", action=argparse.BooleanOptionalAction, default=True, help="Condition on Mapper ID + community descriptor tags")
    p.add_argument("--packed", action=argparse.BooleanOptionalAction, default=True, help="Fixed-shape sequence packing with flex_attention")
    p.add_argument("--pack-tokens", type=int, default=12288, help="Fixed token count per packed microbatch (multiple of 128)")
    p.add_argument("--max-docs-per-pack", type=int, default=64, help="Max songs per packed microbatch")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="Enable torch.compile Triton fusion")
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon", help="MuonWithAdamW or fused AdamW")
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=10)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--min-objects", type=int, default=24)
    p.add_argument("--val-fraction", type=float, default=0.08)
    p.add_argument("--batch-size", type=int, default=4, help="Batch size when --no-packed (and for val loader)")
    p.add_argument("--grad-acc", type=int, default=2, help="Microbatches per optimizer step (default 2 -> ~24k tokens/step when packed)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=3e-4, help="AdamW LR (for embeddings/AdaLN/norms, or all params if --optimizer adamw)")
    p.add_argument("--muon-lr", type=float, default=1.5e-3, help="Muon LR for 2D DiT block weight matrices")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--w-slider", type=float, default=1.25)
    p.add_argument("--w-jump", type=float, default=0.25)
    p.add_argument("--w-bounds", type=float, default=0.25)
    p.add_argument("--w-curve", type=float, default=0.15)
    p.add_argument("--w-flow", type=float, default=0.15)
    p.add_argument("--w-stream-space", type=float, default=0.10)
    p.add_argument("--w-stack", type=float, default=0.10)
    p.add_argument("--cfg-drop-prob", type=float, default=0.15)
    p.add_argument("--style-drop-prob", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--e2e-every", type=int, default=15)
    p.add_argument("--e2e-maps", type=int, default=12)
    p.add_argument("--e2e-candidates", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--parse-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    train_placement_dit(build_arg_parser().parse_args())
