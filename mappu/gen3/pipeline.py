"""End-to-end Gen-3 inference pipeline: Stage 0 timing -> Stereo Audio -> Gen-3 KV Sampler -> Zero-Delay .osz."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time
import zipfile

import librosa
import numpy as np
from slider import Beatmap
import torch

from mappu.gen3.model import Gen3Config, Gen3Model
from mappu.gen3.sampler import sample_gen3_candidates, select_best_gen3_candidate
from mappu.inference.postprocessor import Postprocessor
from mappu.inference.timing_refine import refine_timing_with_audio
from mappu.placement.model import ensure_triton_libcuda_env
from mappu.placement.schema import _extract_timing_tables, build_global_cond
from mappu.placement.styles import (
    DEFAULT_NEG_TAGS,
    DEFAULT_POS_TAGS,
    STD_TAG_NAMES,
    TAG_TO_IDX,
    encode_tag_names,
    hash_mapper_id,
)
from mappu.rhythm.data import SongFeatureStore
from mappu.rhythm.grid import build_beat_grid_from_redlines
from mappu.rhythm.pipeline import _ensure_cached_song_features

DEFAULT_FEATURE_DIR = Path("/home/drobson03/projects/Mapperatorinator/features")


def load_gen3_checkpoint(ckpt_path: str | Path, *, device: torch.device | str = "cuda", use_ema: bool = True) -> Gen3Model:
    ensure_triton_libcuda_env()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Gen3Config.from_dict(ckpt["config"])
    model = Gen3Model(cfg)
    state = ckpt.get("ema_model") if (use_ema and ckpt.get("ema_model") is not None) else ckpt["model"]
    # Strip torch.compile `_orig_mod.` prefixes if present
    clean = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(clean, strict=True)
    model.to(device).eval()
    return model


def generate_gen3_beatmap(
    *,
    audio_path: str | Path,
    ckpt_path: str | Path,
    output_osz: str | Path,
    reference_osu_or_osz: str | Path | None = None,
    redlines: list[tuple[float, float, int]] | None = None,
    refine_timing: bool = True,
    feature_dir: str | Path = DEFAULT_FEATURE_DIR,
    target_sr: float = 5.5,
    circle_size: float = 4.0,
    approach_rate: float = 9.2,
    overall_difficulty: float = 8.5,
    hp_drain_rate: float = 5.2,
    slider_multiplier: float = 1.75,
    year: float = 2024.0,
    mapper_id: int = 0,
    pos_tags: list[str] | None = None,
    neg_tags: list[str] | None = None,
    title: str = "Generated",
    artist: str = "Unknown",
    version: str = "Gen3 5.5",
    background_path: str | Path | None = None,
    num_candidates: int = 6,
    temperature: float = 0.88,
    top_p: float = 0.92,
    cfg_scale: float = 1.25,
    apply_physics: bool = True,
    seed: int = 42,
) -> dict:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audio_path = Path(audio_path)
    feature_dir = Path(feature_dir)
    output_osz = Path(output_osz)

    model = load_gen3_checkpoint(ckpt_path, device=device, use_ema=True)
    need_stems = bool(model.cfg.stems_dim > 0)
    need_topline = bool(model.cfg.topline_dim > 0)

    if need_stems or need_topline:
        digest, song_dur_ms = _ensure_cached_song_features(
            audio_path, feature_dir, need_topline=need_topline, device=device
        )
    else:
        from mappu.conditioning.auxiliary import _file_digest
        digest = _file_digest(str(audio_path.resolve()), 1.0)
        song_dur_ms = float(librosa.get_duration(path=str(audio_path)) * 1000.0)
    store = SongFeatureStore(
        feature_dir,
        use_spec=True,
        use_stems=need_stems,
        use_topline=need_topline,
    )
    store.ensure_spec_cached({digest: str(audio_path.resolve())}, num_workers=1)

    all_tps = None
    bg_path = Path(background_path) if background_path and Path(background_path).is_file() else None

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
        raise ValueError("Provide --redlines or --ref-osu/.osz for Stage 0 timing.")

    if refine_timing:
        from datetime import timedelta
        from slider import TimingPoint
        raw_tps = [
            TimingPoint(timedelta(milliseconds=float(o)), float(mpb), int(m), 2, 0, 70, None, False)
            for o, mpb, m in redlines
        ]
        wav, sr_hz = librosa.load(str(audio_path), sr=16000, mono=True)
        refined = refine_timing_with_audio(raw_tps, wav, sample_rate=sr_hz)
        redlines = [
            (tp.offset.total_seconds() * 1000.0, float(tp.ms_per_beat), int(tp.meter))
            for tp in refined
        ]
        all_tps = None

    # Roll first redline back by integer bars if it starts late so intro beats stay aligned
    r0_off, r0_mpb, r0_meter = redlines[0]
    bar_ms = float(r0_mpb) * max(1, int(r0_meter))
    if r0_off > bar_ms:
        n_back = int(r0_off // bar_ms)
        redlines = [(r0_off - n_back * bar_ms, r0_mpb, r0_meter), *redlines[1:]]

    start_ms = max(0.0, float(redlines[0][0]))
    end_ms = max(start_ms + 5000.0, song_dur_ms - 500.0)
    slot_time, beat_pos, _subdiv, grid_cond = build_beat_grid_from_redlines(
        redlines, start_ms, end_ms, all_tps=all_tps
    )

    spec_grid = store.sample_spec(digest, slot_time, audio_path=str(audio_path))
    stems_grid, topline_grid = (
        store.sample_features(digest, slot_time) if (need_stems or need_topline) else (None, None)
    )

    global_cond = build_global_cond(
        target_sr=target_sr,
        aim_sr=target_sr * 0.52,
        speed_sr=target_sr * 0.48,
        circle_size=circle_size,
        approach_rate=approach_rate,
        overall_difficulty=overall_difficulty,
        slider_multiplier=slider_multiplier,
        year=year,
    )
    pos_tv = encode_tag_names(pos_tags) if pos_tags else None
    neg_tv = encode_tag_names(neg_tags) if neg_tags else None
    for label, tag_list in (("pos_tags", pos_tags), ("neg_tags", neg_tags)):
        if tag_list:
            unknown = [t for t in tag_list if str(t).strip() not in TAG_TO_IDX]
            if unknown:
                print(f"[Gen3] WARNING: ignoring unknown {label}: {unknown} (run --list-tags to see valid names)", flush=True)

    cands = sample_gen3_candidates(
        model,
        spec=spec_grid,
        grid_cond=grid_cond,
        beat_pos=beat_pos,
        slot_time_ms=slot_time,
        global_cond=global_cond,
        slider_multiplier=slider_multiplier,
        stems=stems_grid,
        topline=topline_grid,
        mapper_id=mapper_id,
        pos_tag_vec=pos_tv,
        neg_tag_vec=neg_tv,
        num_candidates=num_candidates,
        temperature=temperature,
        top_p=top_p,
        cfg_scale=cfg_scale,
        apply_physics=apply_physics,
        seed=seed,
        device=device,
    )

    bg_line = f'0,0,"{bg_path.name}",0,0' if bg_path is not None else ""
    osu_kwargs = dict(
        title=title,
        artist=artist,
        version=version,
        audio_filename=audio_path.name,
        background_line=bg_line,
        circle_size=circle_size,
        approach_rate=approach_rate,
        overall_difficulty=overall_difficulty,
        hp_drain_rate=hp_drain_rate,
        slider_multiplier=slider_multiplier,
    )
    best_osu, best_info, best_idx = select_best_gen3_candidate(
        cands,
        slot_time_ms=slot_time,
        beat_pos=beat_pos,
        redlines=redlines,
        target_sr=target_sr,
        osu_kwargs=osu_kwargs,
    )

    output_osz.parent.mkdir(parents=True, exist_ok=True)
    osu_out = output_osz.with_suffix(".osu")
    osu_out.write_text(best_osu, encoding="utf-8")

    # Export zero-delay .ogg .osz using Postprocessor's proven transcoding pipeline
    class _MinArgs:
        offset = 0
        bpm = 120
        timing_leniency = 15
        start_time = None
        end_time = None
        snap_near_perfect_overlaps = False
        export_osz_zero_delay_ogg = True

    pp = Postprocessor(_MinArgs())
    pp.export_osz(output_osz, best_osu, f"{version}.osu", str(audio_path), str(bg_path) if bg_path else None)

    elapsed = round(time.time() - t0, 2)
    result = {
        **best_info,
        "best_candidate": best_idx + 1,
        "num_candidates": num_candidates,
        "redlines": [(round(o, 2), round(60000.0 / mpb, 3), int(m)) for o, mpb, m in redlines],
        "elapsed_s": elapsed,
        "osu_path": str(osu_out),
        "osz_path": str(output_osz),
    }
    print(f"[Gen3] Generated {output_osz} in {elapsed}s -> {result}", flush=True)
    return result


def _parse_tag_args(raw: list[str] | None) -> list[str] | None:
    if not raw:
        return None
    out: list[str] = []
    for item in raw:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out or None


def main() -> None:
    p = argparse.ArgumentParser(description="Gen-3 Full-Song Beatmap Generator")
    p.add_argument("--list-tags", action="store_true", help="Print all 79 canonical osu!std community tags and exit.")
    p.add_argument("--audio", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--ref-osu", default=None)
    p.add_argument("--bg", default=None, help="Optional background image path.")
    p.add_argument("--no-refine-timing", action="store_true")
    p.add_argument("--sr", type=float, default=5.5)
    p.add_argument("--cs", type=float, default=4.0)
    p.add_argument("--ar", type=float, default=9.2)
    p.add_argument("--od", type=float, default=8.5)
    p.add_argument("--hp", type=float, default=5.2)
    p.add_argument("--sm", type=float, default=1.75)
    p.add_argument("--year", type=float, default=2024.0)
    p.add_argument("--mapper-user-id", type=int, default=0, help="Raw osu! mapper UserId (hashed automatically).")
    p.add_argument("--mapper-id", type=int, default=0, help="Direct hashed mapper bucket [0..4095].")
    p.add_argument("--pos-tags", action="append", default=None, help="Positive style tags (comma-separated or repeatable).")
    p.add_argument("--neg-tags", action="append", default=None, help="Negative style tags for CFG contrast (comma-separated or repeatable).")
    p.add_argument("--default-style-tags", action="store_true", help="Apply DEFAULT_POS_TAGS and DEFAULT_NEG_TAGS.")
    p.add_argument("--title", default="Generated")
    p.add_argument("--artist", default="Unknown")
    p.add_argument("--version", default="Gen3 5.5")
    p.add_argument("--candidates", type=int, default=6)
    p.add_argument("--temp", type=float, default=0.88)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--cfg", type=float, default=1.25)
    p.add_argument("--no-physics", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.list_tags:
        for t in STD_TAG_NAMES:
            print(t)
        return

    if not args.audio or not args.ckpt or not args.out:
        p.error("--audio, --ckpt, and --out are required unless --list-tags is passed.")

    pos_tags = _parse_tag_args(args.pos_tags)
    neg_tags = _parse_tag_args(args.neg_tags)
    if args.default_style_tags:
        pos_tags = list(DEFAULT_POS_TAGS) if pos_tags is None else pos_tags
        neg_tags = list(DEFAULT_NEG_TAGS) if neg_tags is None else neg_tags

    mapper_bucket = int(args.mapper_id)
    if int(args.mapper_user_id) > 0:
        mapper_bucket = hash_mapper_id(int(args.mapper_user_id))

    generate_gen3_beatmap(
        audio_path=args.audio,
        ckpt_path=args.ckpt,
        output_osz=args.out,
        reference_osu_or_osz=args.ref_osu,
        refine_timing=not args.no_refine_timing,
        target_sr=args.sr,
        circle_size=args.cs,
        approach_rate=args.ar,
        overall_difficulty=args.od,
        hp_drain_rate=args.hp,
        slider_multiplier=args.sm,
        year=args.year,
        mapper_id=mapper_bucket,
        pos_tags=pos_tags,
        neg_tags=neg_tags,
        title=args.title,
        artist=args.artist,
        version=args.version,
        background_path=args.bg,
        num_candidates=args.candidates,
        temperature=args.temp,
        top_p=args.top_p,
        cfg_scale=args.cfg,
        apply_physics=not args.no_physics,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
