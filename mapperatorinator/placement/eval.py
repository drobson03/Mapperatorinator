"""Evaluation & .osz re-placement CLI for Stage 2: Full-Song Bidirectional 2D Placement DiT."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import torch

from mapperatorinator.beatmap.metrics import compute_beatmap_metrics
from mapperatorinator.placement.data import (
    load_lazer_records,
    pool_song_stems_for_objects,
    split_records_by_song,
)
from mapperatorinator.placement.export import export_replaced_osz, replace_osu_hit_objects
from mapperatorinator.placement.sampler import audit_placement_prediction, sample_best_placement, sample_placement_batch
from mapperatorinator.placement.schema import build_global_cond, extract_placement_beatmap
from mapperatorinator.placement.styles import DEFAULT_NEG_TAGS, DEFAULT_POS_TAGS
from mapperatorinator.placement.train import load_placement_checkpoint


def _set_sr_only_cond(pm, target_sr: float | None = None):
    sr = float(target_sr if (target_sr is not None and target_sr > 0) else pm.target_sr)
    pm.target_sr = sr
    pm.global_cond = build_global_cond(
        target_sr=sr,
        aim_sr=0.0,
        speed_sr=0.0,
        circle_size=pm.circle_size,
        slider_multiplier=pm.slider_multiplier,
        has_aim_speed=False,
    )
    return pm


def evaluate_val_benchmark(
    ckpt_path: str | Path,
    lazer_dir: str | Path,
    *,
    feature_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    max_maps: int = 24,
    num_candidates: int = 8,
    num_steps: int = 25,
    cfg_scale: float = 1.75,
    export_top_n: int = 5,
    seed: int = 42,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_placement_checkpoint(ckpt_path, device=device, use_ema=True)
    use_audio = bool(model.cfg.audio_dim > 0)
    records = load_lazer_records(
        lazer_dir,
        feature_dir=feature_dir if use_audio else None,
        num_workers=8,
    )
    _train_recs, val_recs = split_records_by_song(records, val_fraction=0.08, seed=seed)
    eligible = [r for r in val_recs if 200 <= len(r["obj_type"]) <= 1800 and Path(r["beatmap_path"]).is_file()]
    rng = np.random.default_rng(7)
    pick = rng.choice(len(eligible), size=min(max_maps, len(eligible)), replace=False)

    rows = []
    out_path = Path(out_dir) if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    exported = 0
    for idx in pick:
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
        stems = rec.get("audio_stems") if (use_audio and rec.get("has_audio", False)) else None
        use_style = bool(getattr(model.cfg, "tag_dim", 0) > 0)
        p_tags = DEFAULT_POS_TAGS if use_style else None
        n_tags = DEFAULT_NEG_TAGS if use_style else None

        # 1. Full conditioning (SR + AimSR + SpeedSR)
        best_pred_full, _osu_full, aud_full, all_full = sample_best_placement(
            model, pm, osu_text,
            num_candidates=num_candidates, num_steps=num_steps, cfg_scale=cfg_scale,
            target_sr=pm.target_sr, audio_stems=stems,
            pos_tags=p_tags, neg_tags=n_tags, device=device, seed=seed,
        )
        aud_bo1_full = all_full[0]

        # 2. SR-only conditioning (no AimSR / SpeedSR — matches real inference where only target_sr is known)
        pm_sr = extract_placement_beatmap(
            bm_path,
            target_sr=rec["target_sr"],
            aim_sr=0.0,
            speed_sr=0.0,
            beatmap_id=rec["beatmap_id"],
            beatmap_set_id=rec["beatmap_set_id"],
            audio_path=rec["audio_path"],
            beatmap_path=rec["beatmap_path"],
        )
        assert pm_sr is not None
        best_pred_sr, _osu_sr, aud_sr, all_sr = sample_best_placement(
            model, pm_sr, osu_text,
            num_candidates=num_candidates, num_steps=num_steps, cfg_scale=cfg_scale,
            target_sr=pm_sr.target_sr, audio_stems=stems,
            pos_tags=p_tags, neg_tags=n_tags, device=device, seed=seed + 100,
        )
        aud_bo1_sr = all_sr[0]

        rows.append({
            "beatmap_id": pm.beatmap_id,
            "n_objects": pm.n_objects,
            "target_sr": pm.target_sr,
            "human": vars(hum_aud),
            "dit_bo1_sr_only": vars(aud_bo1_sr),
            "dit_bok_sr_only": vars(aud_sr),
            "dit_bo1_full": vars(aud_bo1_full),
            "dit_bok_full": vars(aud_full),
        })

        if out_path and exported < export_top_n and rec["audio_path"] and Path(rec["audio_path"]).is_file():
            # Prefer 4.5-6.5* maps for playtesting exports
            if 4.2 <= pm.target_sr <= 6.8 or exported < 2:
                osz_file = out_path / f"val_{pm.beatmap_id}_{pm.target_sr:.2f}star_PlacementDiT.osz"
                export_replaced_osz(
                    bm_path,
                    rec["audio_path"],
                    best_pred_sr,
                    pm_sr,
                    osz_file,
                    version_suffix=f"(PlacementDiT {pm.target_sr:.2f}*)",
                    zero_delay_ogg=True,
                )
                exported += 1

    def _agg(key: str) -> dict[str, float]:
        if not rows:
            return {}
        return {
            "sr_mae": float(np.mean([abs(r[key]["stars"] - r["target_sr"]) for r in rows])),
            "mean_sr": float(np.mean([r[key]["stars"] for r in rows])),
            "teleports": float(np.mean([r[key]["teleports"] for r in rows])),
            "cross_screen": float(np.mean([r[key]["cross_screen_jumps"] for r in rows])),
            "fast_180": float(np.mean([r[key]["fast_180_snaps"] for r in rows])),
            "oob_points": float(np.mean([r[key]["oob_points"] for r in rows])),
            "ov1r_pct": float(np.mean([r[key]["overlap_1r_pct"] for r in rows])),
            "sloppy_stacks": float(np.mean([r[key].get("sloppy_stacks", 0.0) for r in rows])),
            "stream_jitter_deg": float(np.mean([r[key].get("stream_jitter_deg", 0.0) for r in rows])),
        }

    summary = {
        "n_maps": len(rows),
        "human": _agg("human"),
        "dit_bo1_sr_only": _agg("dit_bo1_sr_only"),
        "dit_bok_sr_only": _agg("dit_bok_sr_only"),
        "dit_bo1_full": _agg("dit_bo1_full"),
        "dit_bok_full": _agg("dit_bok_full"),
    }
    if out_path:
        (out_path / "val_benchmark.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def replace_osz_with_dit(
    ckpt_path: str | Path,
    input_osz: str | Path,
    output_osz: str | Path,
    *,
    target_sr: float = 5.5,
    feature_dir: str | Path | None = None,
    raw_audio_path: str | Path | None = None,
    num_candidates: int = 8,
    num_steps: int = 25,
    cfg_scale: float = 1.75,
    version_suffix: str = "(v13+PlacementDiT)",
    seed: int = 42,
) -> dict:
    """Re-place all 2D positions and slider curves inside an existing .osz using PlacementDiT."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_placement_checkpoint(ckpt_path, device=device, use_ema=True)
    input_osz = Path(input_osz)
    output_osz = Path(output_osz)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(input_osz, "r") as zf:
            zf.extractall(tmp_dir)
        osu_files = sorted(tmp_dir.glob("*.osu"))
        if not osu_files:
            raise FileNotFoundError(f"No .osu file found in {input_osz}")
        osu_path = osu_files[0]
        osu_text = osu_path.read_text(encoding="utf-8", errors="replace")

        audio_files = [p for p in tmp_dir.iterdir() if p.suffix.lower() in (".ogg", ".mp3", ".wav")]
        audio_path = audio_files[0] if audio_files else Path("")

        pm = extract_placement_beatmap(
            osu_path,
            target_sr=target_sr,
            aim_sr=0.0,
            speed_sr=0.0,
            audio_path=str(audio_path),
            beatmap_path=str(osu_path),
        )
        if pm is None:
            raise ValueError(f"Failed to parse beatmap from {input_osz}")

        before_aud = audit_placement_prediction(pm.target, pm, osu_text=osu_text, target_sr=target_sr)

        stems = None
        if model.cfg.audio_dim > 0 and feature_dir:
            stem_src = Path(raw_audio_path) if (raw_audio_path and Path(raw_audio_path).is_file()) else audio_path
            if stem_src.is_file():
                s_arr, found = pool_song_stems_for_objects(stem_src, pm.time_ms, feature_dir)
                if found:
                    stems = s_arr

        use_style = bool(getattr(model.cfg, "tag_dim", 0) > 0)
        best_pred, _best_osu, after_aud, _all = sample_best_placement(
            model,
            pm,
            osu_text,
            num_candidates=num_candidates,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            target_sr=target_sr,
            audio_stems=stems,
            pos_tags=DEFAULT_POS_TAGS if use_style else None,
            neg_tags=DEFAULT_NEG_TAGS if use_style else None,
            device=device,
            seed=seed,
        )

        bg_files = [p for p in tmp_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        export_replaced_osz(
            osu_path,
            audio_path,
            best_pred,
            pm,
            output_osz,
            version_suffix=version_suffix,
            zero_delay_ogg=True,
            extra_files=bg_files,
        )
        return {
            "input_osz": str(input_osz),
            "output_osz": str(output_osz),
            "n_objects": pm.n_objects,
            "used_song_stems": stems is not None,
            "before": vars(before_aud),
            "after": vars(after_aud),
        }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate or apply Stage 2 Placement DiT")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("val", help="Benchmark on held-out osu!lazer validation songs")
    pv.add_argument("--ckpt", required=True)
    pv.add_argument("--lazer", required=True)
    pv.add_argument("--feature-dir", default=None)
    pv.add_argument("--out-dir", default=None)
    pv.add_argument("--max-maps", type=int, default=24)
    pv.add_argument("--num-candidates", type=int, default=8)
    pv.add_argument("--num-steps", type=int, default=25)
    pv.add_argument("--cfg-scale", type=float, default=1.75)
    pv.add_argument("--export-top-n", type=int, default=5)
    pv.add_argument("--seed", type=int, default=42)

    pr = sub.add_parser("replace-osz", help="Re-place an existing .osz with Placement DiT")
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("--input-osz", required=True)
    pr.add_argument("--output-osz", required=True)
    pr.add_argument("--target-sr", type=float, default=5.5)
    pr.add_argument("--feature-dir", default=None)
    pr.add_argument("--raw-audio", default=None)
    pr.add_argument("--num-candidates", type=int, default=8)
    pr.add_argument("--num-steps", type=int, default=25)
    pr.add_argument("--cfg-scale", type=float, default=1.75)
    pr.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.cmd == "val":
        evaluate_val_benchmark(
            args.ckpt,
            args.lazer,
            feature_dir=args.feature_dir,
            out_dir=args.out_dir,
            max_maps=args.max_maps,
            num_candidates=args.num_candidates,
            num_steps=args.num_steps,
            cfg_scale=args.cfg_scale,
            export_top_n=args.export_top_n,
            seed=args.seed,
        )
    elif args.cmd == "replace-osz":
        res = replace_osz_with_dit(
            args.ckpt,
            args.input_osz,
            args.output_osz,
            target_sr=args.target_sr,
            feature_dir=args.feature_dir,
            raw_audio_path=args.raw_audio,
            num_candidates=args.num_candidates,
            num_steps=args.num_steps,
            cfg_scale=args.cfg_scale,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
