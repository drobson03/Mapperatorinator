"""End-to-end Gen-2 Beatmap Generator: Stage 0 (Timing) -> Stage 1 (Rhythm Conformer) -> Stage 2 (Placement DiT)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from slider import Beatmap
import torch

from mapperatorinator.conditioning.auxiliary import Features, _file_digest, atomic_write
from mapperatorinator.placement.data import pool_song_stems_for_objects
from mapperatorinator.placement.export import export_replaced_osz, replace_osu_hit_objects
from mapperatorinator.placement.sampler import audit_placement_prediction, sample_best_placement
from mapperatorinator.placement.schema import _extract_timing_tables, build_global_cond, extract_placement_beatmap
from mapperatorinator.placement.styles import DEFAULT_NEG_TAGS, DEFAULT_POS_TAGS
from mapperatorinator.placement.train import load_placement_checkpoint
from mapperatorinator.rhythm.data import SongFeatureStore
from mapperatorinator.rhythm.grid import build_beat_grid_from_redlines, grid_to_osu_text
from mapperatorinator.rhythm.sampler import sample_rhythm_batch
from mapperatorinator.rhythm.train import load_rhythm_checkpoint


def _ensure_cached_song_features(
    audio_path: Path,
    feature_dir: Path,
    *,
    need_topline: bool,
    device: torch.device,
) -> tuple[str, float]:
    """Ensure BS-RoFormer `song_stems` (and optional `song_topline`) are saved to `feature_dir`."""
    names = ("song_stems", "song_topline") if need_topline else ("song_stems",)
    resolved = str(audio_path.resolve())
    digest = _file_digest(resolved, 1.0)
    feats = Features(names, directory=feature_dir)
    dur_ms = 0.0
    extracted_any = False
    for name in names:
        path = feats._song_path(name, digest)
        if not path.is_file():
            track, dur = feats._extract_song_track(name, resolved, 1.0, device)
            tensors = {
                "features": track.to(torch.bfloat16).contiguous(),
                "duration_ms": torch.tensor([float(dur)], dtype=torch.float64),
            }
            atomic_write(path, lambda temp, _t=tensors: save_file(_t, temp))
            dur_ms = max(dur_ms, float(dur))
            extracted_any = True
        else:
            with safe_open(path, "pt") as f:
                dur_ms = max(dur_ms, float(f.get_tensor("duration_ms").item()))
    if extracted_any:
        feats._shared.clear()
        feats.providers.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return digest, dur_ms


def generate_gen2_beatmap(
    *,
    rhythm_ckpt: str | Path,
    placement_ckpt: str | Path,
    audio_path: str | Path,
    output_osz: str | Path,
    feature_dir: str | Path,
    reference_osu_or_osz: str | Path | None = None,
    redlines: list[tuple[float, float, int]] | None = None,
    target_sr: float = 5.5,
    circle_size: float = 4.0,
    approach_rate: float = 9.2,
    overall_difficulty: float = 8.5,
    hp_drain_rate: float = 5.5,
    slider_multiplier: float = 1.6,
    title: str = "Generated",
    artist: str = "Unknown",
    version: str = "Gen2 Stage1+2 5.5",
    background_path: str | Path | None = None,
    rhythm_candidates: int = 6,
    placement_candidates: int = 4,
    rhythm_steps: int = 24,
    placement_steps: int = 25,
    rhythm_temp: float = 0.88,
    cfg_scale: float = 1.35,
    off_halfbeat_penalty: float = 1.0,
    seed: int = 42,
) -> dict:
    """Run complete Stage 1 (Rhythm Conformer) -> Stage 2 (Placement DiT) generation with zero V32 map decoding."""
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audio_path = Path(audio_path)
    feature_dir = Path(feature_dir)
    output_osz = Path(output_osz)

    r_model = load_rhythm_checkpoint(rhythm_ckpt, device=device, use_ema=True)
    p_model = load_placement_checkpoint(placement_ckpt, device=device, use_ema=True)
    need_spec = bool(getattr(r_model.cfg, "spec_dim", 0) > 0)
    need_stems = bool(getattr(r_model.cfg, "stems_dim", 0) > 0 or getattr(p_model.cfg, "audio_dim", 0) > 0)
    need_topline = bool(getattr(r_model.cfg, "topline_dim", 0) > 0)

    digest, song_dur_ms = _ensure_cached_song_features(
        audio_path, feature_dir, need_topline=need_topline, device=device
    )
    store = SongFeatureStore(
        feature_dir,
        use_spec=need_spec,
        use_stems=need_stems,
        use_topline=need_topline,
    )
    if need_spec:
        store.ensure_spec_cached({digest: str(audio_path.resolve())}, num_workers=1)

    all_tps = None
    extra_bg: list[Path] = []
    if background_path and Path(background_path).is_file():
        extra_bg.append(Path(background_path))

    # Extract redlines (and optional metadata/background) from a reference .osu / .osz if supplied
    if redlines is None and reference_osu_or_osz is not None:
        ref = Path(reference_osu_or_osz)
        if ref.suffix.lower() == ".osz":
            with tempfile.TemporaryDirectory() as tmp:
                tdir = Path(tmp)
                with zipfile.ZipFile(ref, "r") as zf:
                    zf.extractall(tdir)
                osu_p = sorted(tdir.glob("*.osu"))[0]
                bm = Beatmap.parse(osu_p.read_text(encoding="utf-8-sig").lstrip("\ufeff"))
                redlines, all_tps = _extract_timing_tables(bm)
                title = bm.title or title
                artist = bm.artist or artist
        else:
            bm = Beatmap.parse(ref.read_text(encoding="utf-8-sig").lstrip("\ufeff"))
            redlines, all_tps = _extract_timing_tables(bm)
            title = bm.title or title
            artist = bm.artist or artist

    if not redlines:
        raise ValueError("Provide either --redlines or --ref-osu/.osz for beat-grid timing.")

    # If the first redline starts late into the track, roll it back by integer bars to preserve beat phase
    r0_off, r0_mpb, r0_meter = redlines[0]
    bar_ms = float(r0_mpb) * max(1, int(r0_meter))
    if r0_off > bar_ms:
        n_bars_back = int(r0_off // bar_ms)
        redlines = [(r0_off - n_bars_back * bar_ms, r0_mpb, r0_meter), *redlines[1:]]

    start_ms = max(0.0, float(redlines[0][0]))
    end_ms = max(start_ms + 5000.0, song_dur_ms - 500.0)
    slot_time, beat_pos, subdiv, grid_cond = build_beat_grid_from_redlines(
        redlines, start_ms, end_ms, all_tps=all_tps
    )

    spec_grid = store.sample_spec(digest, slot_time, audio_path=str(audio_path)) if need_spec else None
    stems_grid, topline_grid = store.sample_features(digest, slot_time)
    if need_spec and (spec_grid is None or float(spec_grid.float().abs().sum().item()) <= 0.0):
        raise RuntimeError(f"Failed to load non-zero song_spec for {audio_path} (digest={digest})")
    if need_stems and (stems_grid is None or float(stems_grid.float().abs().sum().item()) <= 0.0):
        raise RuntimeError(f"Failed to load non-zero song_stems for {audio_path} (digest={digest})")
    if need_topline and (topline_grid is None or float(topline_grid.float().abs().sum().item()) <= 0.0):
        raise RuntimeError(f"Failed to load non-zero song_topline for {audio_path} (digest={digest})")
    g_cond = build_global_cond(
        target_sr=target_sr,
        aim_sr=0.0,
        speed_sr=0.0,
        circle_size=circle_size,
        approach_rate=approach_rate,
        overall_difficulty=overall_difficulty,
        slider_multiplier=slider_multiplier,
        has_aim_speed=False,
    )

    # Stage 1: Sample K full-song rhythm skeletons via exact MDLM reverse unmasking
    # Note: Do NOT pass "streams/flow aim" to Stage 1 (only style/clean), reserving flow-aim tags for Stage 2.
    use_r_style = bool(getattr(r_model.cfg, "tag_dim", 0) > 0)
    rhythm_pos_tags = ("style/clean",) if use_r_style else None
    rhythm_neg_tags = ("style/messy", "expression/chaotic") if use_r_style else None
    toks_k, nc_k, sv_k = sample_rhythm_batch(
        r_model,
        beat_pos,
        subdiv,
        grid_cond,
        g_cond,
        audio_spec=spec_grid,
        audio_stems=stems_grid if getattr(r_model.cfg, "stems_dim", 0) > 0 else None,
        audio_topline=topline_grid,
        num_candidates=rhythm_candidates,
        num_steps=rhythm_steps,
        temperature=rhythm_temp,
        cfg_scale=cfg_scale,
        off_halfbeat_penalty=off_halfbeat_penalty,
        pos_tags=rhythm_pos_tags,
        neg_tags=rhythm_neg_tags,
        device=device,
        seed=seed,
    )

    # Stage 2: Place all K rhythm skeletons with PlacementDiT and select the best via Blood rosu-pp + playability!
    use_p_style = bool(getattr(p_model.cfg, "tag_dim", 0) > 0)
    best_score = float("inf")
    best_bundle = None
    cand_summaries = []

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        for ri in range(rhythm_candidates):
            skel_osu, n_objs = grid_to_osu_text(
                toks_k[ri],
                nc_k[ri],
                sv_k[ri],
                slot_time,
                beat_pos,
                redlines,
                audio_filename=audio_path.name,
                title=title,
                artist=artist,
                version=version,
                background_filename=extra_bg[0].name if extra_bg else "",
                circle_size=circle_size,
                approach_rate=approach_rate,
                overall_difficulty=overall_difficulty,
                hp_drain_rate=hp_drain_rate,
                slider_multiplier=slider_multiplier,
            )
            if n_objs < 20:
                continue
            skel_path = tdir / f"skel_{ri}.osu"
            skel_path.write_text(skel_osu, encoding="utf-8")
            pm = extract_placement_beatmap(
                skel_path,
                target_sr=target_sr,
                aim_sr=0.0,
                speed_sr=0.0,
                audio_path=str(audio_path),
                beatmap_path=str(skel_path),
            )
            if pm is None:
                continue
            obj_stems, found_s = pool_song_stems_for_objects(audio_path, pm.time_ms, feature_dir)
            pred, gen_osu, aud, _ = sample_best_placement(
                p_model,
                pm,
                skel_osu,
                num_candidates=placement_candidates,
                num_steps=placement_steps,
                cfg_scale=1.75,
                target_sr=target_sr,
                audio_stems=obj_stems if found_s else None,
                pos_tags=DEFAULT_POS_TAGS if use_p_style else None,
                neg_tags=DEFAULT_NEG_TAGS if use_p_style else None,
                device=device,
                seed=seed + ri * 31,
            )
            cand_summaries.append({
                "rhythm_idx": ri,
                "n_objects": pm.n_objects,
                "stars": round(aud.stars, 2),
                "pp": round(aud.pp, 1),
                "teleports": aud.teleports,
                "cross_screen": aud.cross_screen_jumps,
                "fast_180": aud.fast_180_snaps,
                "ov1r_pct": round(aud.overlap_1r_pct, 1),
                "score": round(aud.score, 2),
            })
            if aud.score < best_score:
                best_score = aud.score
                best_bundle = (skel_path, pred, pm, aud)

        if best_bundle is None:
            raise RuntimeError("No valid rhythm+placement candidates were generated.")

        skel_path, best_pred, best_pm, best_aud = best_bundle
        export_replaced_osz(
            skel_path,
            audio_path,
            best_pred,
            best_pm,
            output_osz,
            version_suffix="",
            creator_override="Mapperatorinator-Gen2",
            zero_delay_ogg=True,
            extra_files=extra_bg,
        )

    return {
        "output_osz": str(output_osz),
        "elapsed_sec": round(time.time() - t_start, 2),
        "n_slots": int(len(slot_time)),
        "n_objects": best_pm.n_objects,
        "best": vars(best_aud),
        "candidates": cand_summaries,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end Gen-2 beatmap generator (Stage 1 Rhythm + Stage 2 Placement)")
    p.add_argument("--rhythm-ckpt", required=True)
    p.add_argument("--placement-ckpt", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--output-osz", required=True)
    p.add_argument("--feature-dir", required=True)
    p.add_argument("--ref", required=True, help="Reference .osu or .osz providing clean timing redlines")
    p.add_argument("--target-sr", type=float, default=5.5)
    p.add_argument("--background", default=None)
    p.add_argument("--rhythm-candidates", type=int, default=6)
    p.add_argument("--placement-candidates", type=int, default=4)
    p.add_argument("--rhythm-steps", type=int, default=24)
    p.add_argument("--placement-steps", type=int, default=25)
    p.add_argument("--temp", type=float, default=0.88)
    p.add_argument("--cfg-scale", type=float, default=1.35)
    p.add_argument("--burst-penalty", type=float, default=1.0, help="Off-halfbeat logit penalty (higher = cleaner, fewer 1/4 bursts)")
    p.add_argument("--version", default="Gen2 Stage1+2 5.5")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    res = generate_gen2_beatmap(
        rhythm_ckpt=args.rhythm_ckpt,
        placement_ckpt=args.placement_ckpt,
        audio_path=args.audio,
        output_osz=args.output_osz,
        feature_dir=args.feature_dir,
        reference_osu_or_osz=args.ref,
        target_sr=args.target_sr,
        background_path=args.background,
        rhythm_candidates=args.rhythm_candidates,
        placement_candidates=args.placement_candidates,
        rhythm_steps=args.rhythm_steps,
        placement_steps=args.placement_steps,
        rhythm_temp=args.temp,
        cfg_scale=args.cfg_scale,
        off_halfbeat_penalty=args.burst_penalty,
        version=args.version,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
