"""End-to-end Gen-3 inference pipeline: Stage 0 timing -> Stereo Audio -> Gen-3 KV Sampler -> Zero-Delay .osz."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any
import zipfile

import librosa
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_file, save_file as save_safetensors_file
from slider import Beatmap
import torch

from mappu.beatmap.breaks import add_break_periods
from mappu.gen3.model import Gen3Config, Gen3Model
from mappu.gen3.sampler import sample_gen3_candidates, select_best_gen3_candidate
from mappu.inference.postprocessor import Postprocessor
from mappu.inference.timing_refine import detect_audio_redlines, refine_timing_with_audio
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

DEFAULT_GEN3_REPO = "drobson03/mappu-gen3"
SAFETENSORS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"


def default_feature_dir() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return cache_root / "mappu" / "features"


DEFAULT_FEATURE_DIR = default_feature_dir()


def _clean_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k.replace("_orig_mod.", ""): v.detach().cpu().contiguous().clone()
        for k, v in state.items()
    }


def save_gen3_safetensors(
    out_dir: str | Path,
    model_or_state: Gen3Model | dict[str, torch.Tensor],
    cfg: Gen3Config | dict[str, Any] | None = None,
    *,
    metadata: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """Save Gen-3 weights as safe `model.safetensors` + `config.json` (zero pickle)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if isinstance(model_or_state, Gen3Model):
        raw = model_or_state._orig_mod if hasattr(model_or_state, "_orig_mod") else model_or_state
        state = _clean_state_dict(raw.state_dict())
        cfg_dict = raw.cfg.to_dict() if cfg is None else (cfg.to_dict() if isinstance(cfg, Gen3Config) else dict(cfg))
    else:
        if cfg is None:
            raise ValueError("cfg is required when saving a raw state_dict.")
        state = _clean_state_dict(model_or_state)
        cfg_dict = cfg.to_dict() if isinstance(cfg, Gen3Config) else dict(cfg)

    meta = {"format": "mappu-gen3", "config": json.dumps(cfg_dict, sort_keys=True)}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    weights_path = out_path / SAFETENSORS_FILENAME
    config_path = out_path / CONFIG_FILENAME
    save_safetensors_file(state, str(weights_path), metadata=meta)
    config_path.write_text(json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return weights_path, config_path


def export_pt_to_safetensors(
    pt_path: str | Path,
    out_dir: str | Path,
    *,
    use_ema: bool = True,
) -> tuple[Path, Path]:
    """Convert a legacy `.pt` Gen-3 checkpoint into `model.safetensors` + `config.json`."""
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = Gen3Config.from_dict(ckpt["config"])
    state = ckpt.get("ema_model") if (use_ema and ckpt.get("ema_model") is not None) else ckpt["model"]
    meta = {
        "source_ema": str(bool(use_ema and ckpt.get("ema_model") is not None)).lower(),
    }
    if "step" in ckpt:
        meta["step"] = str(int(ckpt["step"]))
    if "epoch" in ckpt:
        meta["epoch"] = str(int(ckpt["epoch"]))
    return save_gen3_safetensors(out_dir, state, cfg, metadata=meta)


def _load_safetensors_and_config(weights_path: Path, config_path: Path | None = None) -> tuple[Gen3Config, dict[str, torch.Tensor]]:
    cfg_dict: dict[str, Any] | None = None
    if config_path is not None and config_path.is_file():
        cfg_dict = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        sibling = weights_path.parent / CONFIG_FILENAME
        if sibling.is_file():
            cfg_dict = json.loads(sibling.read_text(encoding="utf-8"))
        else:
            with safe_open(str(weights_path), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
                if "config" in meta:
                    cfg_dict = json.loads(meta["config"])
    if cfg_dict is None:
        raise FileNotFoundError(
            f"Could not find {CONFIG_FILENAME} next to {weights_path} or embedded 'config' metadata."
        )
    state = load_safetensors_file(str(weights_path), device="cpu")
    return Gen3Config.from_dict(cfg_dict), state


def _resolve_gen3_source(
    ckpt_path: str | Path | None,
    *,
    revision: str | None = None,
) -> tuple[str, Path, Path | None]:
    """Resolve a local path or Hugging Face repo ID into `(kind, weights_path, config_path)`."""
    spec = DEFAULT_GEN3_REPO if ckpt_path is None else str(ckpt_path)
    p = Path(spec)
    if p.is_dir():
        st = p / SAFETENSORS_FILENAME
        if st.is_file():
            cfg_p = p / CONFIG_FILENAME
            return "safetensors", st, cfg_p if cfg_p.is_file() else None
        pt_cands = [p / "best_weights.pt", p / "best.pt"]
        for cand in pt_cands:
            if cand.is_file():
                return "pt", cand, None
        raise FileNotFoundError(f"No {SAFETENSORS_FILENAME} or best_weights.pt found in {p}")

    if p.is_file():
        if p.suffix.lower() == ".safetensors":
            cfg_p = p.parent / CONFIG_FILENAME
            return "safetensors", p, cfg_p if cfg_p.is_file() else None
        return "pt", p, None

    # Treat `owner/repo` (optionally `owner/repo@rev`) as a Hugging Face Hub repository ID.
    if "/" in spec and not spec.startswith((".", "/", "~")):
        repo_id = spec
        rev = revision
        if "@" in repo_id and rev is None:
            repo_id, rev = repo_id.split("@", 1)
        from huggingface_hub import hf_hub_download

        weights_p = Path(hf_hub_download(repo_id=repo_id, filename=SAFETENSORS_FILENAME, revision=rev))
        config_p: Path | None = None
        try:
            config_p = Path(hf_hub_download(repo_id=repo_id, filename=CONFIG_FILENAME, revision=rev))
        except Exception:
            config_p = None
        return "safetensors", weights_p, config_p

    raise FileNotFoundError(f"Gen-3 checkpoint not found: {spec}")


def select_torch_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve `auto`/None to CUDA -> Apple Silicon MPS -> CPU."""
    if isinstance(device, torch.device):
        return device
    spec = (device or "auto").strip().lower()
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_gen3_checkpoint(
    ckpt_path: str | Path | None = None,
    *,
    device: torch.device | str | None = "auto",
    use_ema: bool = True,
    revision: str | None = None,
) -> Gen3Model:
    dev = select_torch_device(device)
    if dev.type == "cuda":
        ensure_triton_libcuda_env()
    kind, weights_path, config_path = _resolve_gen3_source(ckpt_path, revision=revision)
    if kind == "safetensors":
        cfg, state = _load_safetensors_and_config(weights_path, config_path)
    else:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        cfg = Gen3Config.from_dict(ckpt["config"])
        state = ckpt.get("ema_model") if (use_ema and ckpt.get("ema_model") is not None) else ckpt["model"]

    model = Gen3Model(cfg)
    clean = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(clean, strict=True)
    model.to(dev).eval()
    return model


def _resolve_optional_aux_features(
    audio_path: Path,
    feature_dir: Path,
    *,
    model_has_stems: bool,
    model_has_topline: bool,
    aux_mode: str,
    device: torch.device,
) -> tuple[str, float, bool, bool]:
    """Prepare optional BS-RoFormer stems / MuScriptor topline without failing on missing or gated deps."""
    mode = str(aux_mode or "none").strip().lower()
    if mode not in ("none", "stems", "full", "auto"):
        raise ValueError(f"Unsupported aux_mode={aux_mode!r}; expected one of: none, stems, full, auto")

    from mappu.conditioning.auxiliary import _file_digest

    resolved = str(audio_path.resolve())
    digest = _file_digest(resolved, 1.0)
    want_stems = model_has_stems and mode in ("stems", "full", "auto")
    want_topline = model_has_topline and mode in ("full", "auto")

    if not want_stems and not want_topline:
        song_dur_ms = float(librosa.get_duration(path=str(audio_path)) * 1000.0)
        return digest, song_dur_ms, False, False

    use_stems = False
    use_topline = False
    song_dur_ms = 0.0

    if want_stems:
        try:
            digest, dur = _ensure_cached_song_features(
                audio_path, feature_dir, need_topline=False, device=device
            )
            song_dur_ms = max(song_dur_ms, float(dur))
            use_stems = True
        except Exception as exc:
            print(
                f"[Gen3] WARNING: BS-RoFormer stems unavailable ({type(exc).__name__}: {exc}); "
                "falling back to spec-only inference.",
                flush=True,
            )

    if want_topline:
        try:
            digest, dur = _ensure_cached_song_features(
                audio_path, feature_dir, need_topline=True, device=device
            )
            song_dur_ms = max(song_dur_ms, float(dur))
            use_stems = use_stems or model_has_stems
            use_topline = True
        except Exception as exc:
            fallback = "stems-only" if use_stems else "spec-only"
            print(
                f"[Gen3] WARNING: MuScriptor topline unavailable ({type(exc).__name__}: {exc}); "
                f"continuing with {fallback} inference.",
                flush=True,
            )

    if song_dur_ms <= 0.0:
        song_dur_ms = float(librosa.get_duration(path=str(audio_path)) * 1000.0)
    return digest, song_dur_ms, use_stems, use_topline


def read_audio_metadata(audio_path: Path) -> tuple[str, str]:
    """Read `(artist, title)` from audio file tags via ffprobe, falling back to filename parsing."""
    artist = ""
    title = ""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(audio_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            tags = json.loads(proc.stdout).get("format", {}).get("tags", {}) or {}
            lower_tags = {str(k).lower(): str(v).strip() for k, v in tags.items() if v is not None}
            artist = lower_tags.get("artist") or lower_tags.get("album_artist") or ""
            title = lower_tags.get("title") or ""
    except Exception:
        pass

    stem = audio_path.stem.strip()
    if not artist and not title:
        if " - " in stem:
            a, t = stem.split(" - ", 1)
            artist, title = a.strip(), t.strip()
        else:
            title = stem or "Generated"
    elif not title:
        title = stem or "Generated"
    return artist or "Unknown", title or "Generated"


def auto_difficulty_params(target_sr: float) -> dict[str, float]:
    """Choose osu!standard-appropriate AR/OD/HP/SM defaults scaled smoothly by target star rating."""
    sr = float(np.clip(target_sr, 1.5, 9.5))
    ar = round(float(np.clip(5.2 + 0.72 * sr, 6.0, 9.8)), 1)
    od = round(float(np.clip(4.2 + 0.78 * sr, 5.0, 9.5)), 1)
    hp = round(float(np.clip(3.2 + 0.36 * sr, 3.5, 6.5)), 1)
    sm = round(float(np.clip(1.15 + 0.11 * sr, 1.3, 2.1)), 2)
    return {"approach_rate": ar, "overall_difficulty": od, "hp_drain_rate": hp, "slider_multiplier": sm}


def generate_gen3_beatmap(
    *,
    audio_path: str | Path,
    ckpt_path: str | Path | None = None,
    output_osz: str | Path,
    reference_osu_or_osz: str | Path | None = None,
    redlines: list[tuple[float, float, int]] | None = None,
    bpm: float | None = None,
    offset_ms: float | None = None,
    meter: int = 4,
    refine_timing: bool | None = None,
    feature_dir: str | Path | None = None,
    aux_mode: str = "none",
    target_sr: float = 5.5,
    circle_size: float = 4.0,
    approach_rate: float | None = None,
    overall_difficulty: float | None = None,
    hp_drain_rate: float | None = None,
    slider_multiplier: float | None = None,
    year: float = 2024.0,
    mapper_id: int = 0,
    pos_tags: list[str] | None = None,
    neg_tags: list[str] | None = None,
    title: str | None = None,
    artist: str | None = None,
    version: str | None = None,
    background_path: str | Path | None = None,
    num_candidates: int = 6,
    temperature: float = 0.88,
    top_p: float = 0.92,
    cfg_scale: float = 1.25,
    apply_physics: bool = True,
    seed: int = 42,
    revision: str | None = None,
    device: torch.device | str | None = "auto",
) -> dict:
    t0 = time.time()
    dev = select_torch_device(device)
    audio_path = Path(audio_path)
    feature_dir = default_feature_dir() if feature_dir is None else Path(feature_dir)
    output_osz = Path(output_osz)

    auto_diff = auto_difficulty_params(target_sr)
    if approach_rate is None:
        approach_rate = auto_diff["approach_rate"]
    if overall_difficulty is None:
        overall_difficulty = auto_diff["overall_difficulty"]
    if hp_drain_rate is None:
        hp_drain_rate = auto_diff["hp_drain_rate"]
    if slider_multiplier is None:
        slider_multiplier = auto_diff["slider_multiplier"]
    if version is None:
        version = f"Mappu {target_sr:.1f}*"

    model = load_gen3_checkpoint(ckpt_path, device=dev, use_ema=True, revision=revision)
    digest, song_dur_ms, use_stems, use_topline = _resolve_optional_aux_features(
        audio_path,
        feature_dir,
        model_has_stems=bool(model.cfg.stems_dim > 0),
        model_has_topline=bool(model.cfg.topline_dim > 0),
        aux_mode=aux_mode,
        device=dev,
    )
    store = SongFeatureStore(
        feature_dir,
        use_spec=True,
        use_stems=use_stems,
        use_topline=use_topline,
    )
    store.ensure_spec_cached({digest: str(audio_path.resolve())}, num_workers=1)

    all_tps = None
    bg_path = Path(background_path) if background_path and Path(background_path).is_file() else None
    ref_title = None
    ref_artist = None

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
                ref_title = bm.title
                ref_artist = bm.artist
        else:
            bm = Beatmap.parse(ref.read_text(encoding="utf-8-sig").lstrip("\ufeff"))
            redlines, all_tps = _extract_timing_tables(bm)
            ref_title = bm.title
            ref_artist = bm.artist

    if title is None or artist is None:
        tag_artist, tag_title = read_audio_metadata(audio_path)
        if artist is None:
            artist = ref_artist or tag_artist
        if title is None:
            title = ref_title or tag_title

    auto_timed = False
    if not redlines:
        # Stage 0: automatic audio BPM & phase detection (or manual --bpm / --offset)
        wav, sr_hz = librosa.load(str(audio_path), sr=16000, mono=True)
        do_refine = True if refine_timing is None else bool(refine_timing)
        redlines = detect_audio_redlines(
            wav,
            sample_rate=sr_hz,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            refine=do_refine,
        )
        auto_timed = True
        bpm_str = ", ".join(f"{60000.0 / mpb:.2f} BPM @ {off:.0f}ms" for off, mpb, _ in redlines[:4])
        if len(redlines) > 4:
            bpm_str += f" (+{len(redlines) - 4} more)"
        print(f"[Gen3] Auto-detected timing: {bpm_str}", flush=True)
    elif refine_timing is True:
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
        store.sample_features(digest, slot_time) if (use_stems or use_topline) else (None, None)
    )
    if not use_stems:
        stems_grid = None
    if not use_topline:
        topline_grid = None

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
        device=dev,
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
    best_osu = add_break_periods(best_osu)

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
    p = argparse.ArgumentParser(
        description="Mappu Gen-3 Full-Song osu!standard Beatmap Generator",
        epilog="Example: mappu generate song.mp3 --sr 5.5 --default-style-tags",
    )
    p.add_argument("audio_pos", nargs="?", default=None, metavar="AUDIO", help="Input audio file (.mp3, .ogg, .flac, .wav).")
    p.add_argument("--list-tags", action="store_true", help="Print all 79 canonical osu!std community tags and exit.")
    p.add_argument(
        "--export-safetensors",
        default=None,
        metavar="OUT_DIR",
        help="Convert --ckpt (.pt) into safe model.safetensors + config.json in OUT_DIR and exit.",
    )
    p.add_argument("--audio", default=None, help="Input audio file (alternative to positional AUDIO argument).")
    p.add_argument(
        "--ckpt",
        default=None,
        help=f"Local checkpoint (.safetensors dir/file or .pt) or HF repo ID (default: {DEFAULT_GEN3_REPO}).",
    )
    p.add_argument("--revision", default=None, help="Optional Hugging Face git revision for --ckpt repo ID.")
    p.add_argument("-o", "--out", default=None, help="Output .osz path (defaults to '<audio_stem> (Mappu <sr>).osz').")
    p.add_argument("--ref-osu", default=None, help="Optional reference .osu/.osz for exact human redlines & metadata.")
    p.add_argument("--bpm", type=float, default=None, help="Optional manual BPM (skips global tempo search).")
    p.add_argument("--offset", type=float, default=None, help="Optional manual first-beat offset in ms (used with --bpm).")
    p.add_argument("--meter", type=int, default=4, help="Time signature numerator for auto/manual timing (default: 4).")
    p.add_argument("--bg", default=None, help="Optional background image path.")
    p.add_argument("--feature-dir", default=None, help="Cache directory for audio spectrograms and optional stems.")
    p.add_argument(
        "--aux",
        choices=("none", "stems", "full", "auto"),
        default="none",
        help="Optional auxiliary audio encoders: none (default, fast & ungated), stems (BS-RoFormer), full/auto (+MuScriptor with graceful fallback).",
    )
    timing_grp = p.add_mutually_exclusive_group()
    timing_grp.add_argument("--refine-timing", action="store_true", help="Force audio-onset timing refinement even when --ref-osu is given.")
    timing_grp.add_argument("--no-refine-timing", action="store_true", help="Disable audio-onset timing refinement.")
    p.add_argument("--sr", type=float, default=5.5, help="Target star rating (default: 5.5).")
    p.add_argument("--cs", type=float, default=4.0, help="Circle Size (default: 4.0).")
    p.add_argument("--ar", type=float, default=None, help="Approach Rate (auto-scaled from --sr if omitted).")
    p.add_argument("--od", type=float, default=None, help="Overall Difficulty (auto-scaled from --sr if omitted).")
    p.add_argument("--hp", type=float, default=None, help="HP Drain Rate (auto-scaled from --sr if omitted).")
    p.add_argument("--sm", type=float, default=None, help="Base Slider Multiplier (auto-scaled from --sr if omitted).")
    p.add_argument("--year", type=float, default=2024.0)
    p.add_argument("--mapper-user-id", type=int, default=0, help="Raw osu! mapper UserId (hashed automatically).")
    p.add_argument("--mapper-id", type=int, default=0, help="Direct hashed mapper bucket [0..4095].")
    p.add_argument("--pos-tags", action="append", default=None, help="Positive style tags (comma-separated or repeatable).")
    p.add_argument("--neg-tags", action="append", default=None, help="Negative style tags for CFG contrast (comma-separated or repeatable).")
    p.add_argument("--default-style-tags", action="store_true", help="Apply DEFAULT_POS_TAGS and DEFAULT_NEG_TAGS.")
    p.add_argument("--title", default=None, help="Beatmap title (auto-read from audio tags / filename if omitted).")
    p.add_argument("--artist", default=None, help="Beatmap artist (auto-read from audio tags / filename if omitted).")
    p.add_argument("--version", default=None, help="Difficulty name (default: 'Mappu <sr>*').")
    p.add_argument("--candidates", type=int, default=6, help="Best-of-K candidates scored with Blood rosu-pp (default: 6).")
    p.add_argument("--temp", type=float, default=0.88)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--cfg", type=float, default=1.25)
    p.add_argument("--no-physics", action="store_true")
    p.add_argument("--device", default="auto", help="Compute device: auto (CUDA/MPS/CPU), cuda, mps, or cpu.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.list_tags:
        for t in STD_TAG_NAMES:
            print(t)
        return

    if args.export_safetensors:
        if not args.ckpt:
            p.error("--ckpt is required with --export-safetensors.")
        w_path, c_path = export_pt_to_safetensors(args.ckpt, args.export_safetensors, use_ema=True)
        print(f"[Gen3] Exported safetensors weights to {w_path} and {c_path}", flush=True)
        return

    audio_arg = args.audio or args.audio_pos
    if not audio_arg:
        p.error("Provide an input AUDIO path (positional or --audio), or use --list-tags.")

    out_arg = args.out
    if not out_arg:
        stem = Path(audio_arg).stem
        out_arg = f"{stem} (Mappu {args.sr:.1f}).osz"

    refine_flag: bool | None = None
    if args.refine_timing:
        refine_flag = True
    elif args.no_refine_timing:
        refine_flag = False

    pos_tags = _parse_tag_args(args.pos_tags)
    neg_tags = _parse_tag_args(args.neg_tags)
    if args.default_style_tags:
        pos_tags = list(DEFAULT_POS_TAGS) if pos_tags is None else pos_tags
        neg_tags = list(DEFAULT_NEG_TAGS) if neg_tags is None else neg_tags

    mapper_bucket = int(args.mapper_id)
    if int(args.mapper_user_id) > 0:
        mapper_bucket = hash_mapper_id(int(args.mapper_user_id))

    generate_gen3_beatmap(
        audio_path=audio_arg,
        ckpt_path=args.ckpt,
        output_osz=out_arg,
        reference_osu_or_osz=args.ref_osu,
        bpm=args.bpm,
        offset_ms=args.offset,
        meter=args.meter,
        refine_timing=refine_flag,
        feature_dir=args.feature_dir,
        aux_mode=args.aux,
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
        revision=args.revision,
        device=args.device,
    )


if __name__ == "__main__":
    main()
