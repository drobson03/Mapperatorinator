"""Audio-conditioned difficulty parameter prediction and zero-init gated conditioning for V32."""
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

VERSION = 1

PARAM_NAMES = (
    "circle_size",
    "approach_rate",
    "overall_difficulty",
    "hp_drain_rate",
    "slider_multiplier",
)

# (min_val, max_val, round_step, center, scale)
PARAM_SPECS = {
    "circle_size": (2.0, 7.0, 0.1, 4.0, 1.5),
    "approach_rate": (2.0, 10.0, 0.1, 8.5, 1.5),
    "overall_difficulty": (2.0, 10.0, 0.1, 8.0, 1.5),
    "hp_drain_rate": (1.0, 10.0, 0.1, 5.0, 2.0),
    "slider_multiplier": (0.6, 3.6, 0.05, 1.6, 0.5),
}

ACOUSTIC_DIM = 11
FEATURE_DIM = 5 + ACOUSTIC_DIM  # [sr, sr^2, log1p(sr), log1p(dur_s), log1p(bpm/120)] + 11 acoustic features


def pack_diff_params(cs, ar, od, hp, sv, *, device=None, dtype=torch.float32):
    """Pack scalar (CS, AR, OD, HP, SV) into a shape-(5,) float tensor."""
    vals = [
        4.0 if cs is None else float(cs),
        9.0 if ar is None else float(ar),
        8.0 if od is None else float(od),
        5.0 if hp is None else float(hp),
        1.4 if sv is None else float(sv),
    ]
    return torch.tensor(vals, device=device, dtype=dtype)


def normalize_diff_params(params: torch.Tensor) -> torch.Tensor:
    """Normalize raw (..., 5) difficulty parameter tensor around standard osu! midpoints."""
    centers = torch.tensor([PARAM_SPECS[k][3] for k in PARAM_NAMES], device=params.device, dtype=params.dtype)
    scales = torch.tensor([PARAM_SPECS[k][4] for k in PARAM_NAMES], device=params.device, dtype=params.dtype)
    return (params - centers) / scales


def clamp_and_round_params(values) -> dict[str, float]:
    """Clamp predicted 5-vector to valid osu! bounds and snap to standard editor increments."""
    out = {}
    for name, val in zip(PARAM_NAMES, values):
        lo, hi, step, _, _ = PARAM_SPECS[name]
        v = min(hi, max(lo, float(val)))
        v = round(round(v / step) * step, 2)
        out[name] = v
    return out


def extract_acoustic_summary(audio, sample_rate: int = 16000) -> np.ndarray:
    """Extract a compact 11-dim acoustic summary from a 1-D audio waveform.

    Fast (~2-5 ms per full song), deterministic, and identical between training and inference.
    """
    if isinstance(audio, torch.Tensor):
        wav = audio.detach().cpu().float().reshape(-1)
    else:
        wav = torch.as_tensor(audio, dtype=torch.float32).reshape(-1)
    if wav.numel() < 1024:
        return np.zeros(ACOUSTIC_DIM, dtype=np.float32)

    # Cap analysis length to 10 minutes to keep memory bounded on marathon maps.
    max_samples = sample_rate * 600
    if wav.numel() > max_samples:
        wav = wav[:max_samples]

    # Normalize peak so gain differences don't skew energy statistics.
    peak = float(wav.abs().max().item())
    if peak > 1e-6:
        wav = wav / peak

    # 1-second RMS envelope statistics (skipping near-silent intro/outro frames).
    win = max(256, sample_rate)
    hop = max(128, sample_rate // 2)
    frames = wav.unfold(0, win, hop) if wav.numel() >= win else wav.unsqueeze(0)
    rms = frames.pow(2).mean(dim=-1).sqrt()
    active = rms[rms > 0.02]
    if active.numel() < 2:
        active = rms
    log_rms = torch.log(active.clamp_min(1e-5))
    rms_mean = float(log_rms.mean().item())
    rms_std = float(log_rms.std(unbiased=False).item())
    rms_p10 = float(torch.quantile(active, 0.10).item())
    rms_p90 = float(torch.quantile(active, 0.90).item())
    dyn_range = float(math.log((rms_p90 + 1e-4) / (rms_p10 + 1e-4)))

    # Short-time magnitude spectrum for spectral flux (onset density) and spectral shape.
    n_fft = 1024
    stft_hop = 512
    # Subsample up to 180 seconds evenly across the active song for fast STFT.
    max_stft_samples = sample_rate * 180
    if wav.numel() > max_stft_samples:
        start = (wav.numel() - max_stft_samples) // 2
        stft_wav = wav[start:start + max_stft_samples]
    else:
        stft_wav = wav
    window = torch.hann_window(n_fft)
    spec = torch.stft(stft_wav, n_fft=n_fft, hop_length=stft_hop, window=window, return_complex=True).abs()
    # spec: (freq_bins, time_frames)
    if spec.shape[1] < 2:
        return np.array([rms_mean, rms_std, math.log(rms_p90 + 1e-5), dyn_range, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    log_spec = torch.log1p(spec)
    flux = (log_spec[:, 1:] - log_spec[:, :-1]).clamp_min(0.0).mean(dim=0)
    flux_mean = float(flux.mean().item())
    flux_std = float(flux.std(unbiased=False).item())
    flux_p90 = float(torch.quantile(flux, 0.90).item())

    power = spec.pow(2)
    total_power = power.sum(dim=0).clamp_min(1e-8)
    freqs = torch.linspace(0.0, 1.0, spec.shape[0])
    centroid = (power * freqs[:, None]).sum(dim=0) / total_power
    cent_mean = float(centroid.mean().item())
    cent_std = float(centroid.std(unbiased=False).item())

    # Low-frequency (bass/kick < ~400 Hz) and high-frequency (cymbals/treble > ~3 kHz) energy ratios.
    nyquist = sample_rate / 2.0
    low_bin = max(1, int(round(400.0 / nyquist * spec.shape[0])))
    high_bin = min(spec.shape[0] - 1, int(round(3000.0 / nyquist * spec.shape[0])))
    low_ratio = float((power[:low_bin].sum(dim=0) / total_power).mean().item())
    high_ratio = float((power[high_bin:].sum(dim=0) / total_power).mean().item())

    return np.array(
        [
            rms_mean,
            rms_std,
            math.log(rms_p90 + 1e-5),
            dyn_range,
            flux_mean,
            flux_std,
            flux_p90,
            cent_mean,
            cent_std,
            low_ratio,
            high_ratio,
        ],
        dtype=np.float32,
    )


def build_predictor_features(
    target_difficulty: float,
    duration_sec: float,
    bpm: float,
    acoustic_summary: np.ndarray,
) -> np.ndarray:
    """Assemble the full 16-dim feature vector for DifficultyParamsPredictor."""
    sr = max(0.5, min(12.0, float(target_difficulty)))
    dur = max(1.0, float(duration_sec))
    bpm_clamped = max(40.0, min(360.0, float(bpm) if (bpm and bpm > 0) else 150.0))
    meta = np.array(
        [
            sr,
            sr * sr / 25.0,
            math.log1p(sr),
            math.log1p(dur / 60.0),
            math.log1p(bpm_clamped / 120.0),
        ],
        dtype=np.float32,
    )
    return np.concatenate([meta, np.asarray(acoustic_summary, dtype=np.float32)], axis=0)


class DifficultyParamsPredictor(nn.Module):
    """Predicts (CS, AR, OD, HP, SliderMultiplier) from target SR, BPM, duration, and audio stats."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.register_buffer("low", torch.tensor([PARAM_SPECS[k][0] for k in PARAM_NAMES], dtype=torch.float32))
        self.register_buffer("high", torch.tensor([PARAM_SPECS[k][1] for k in PARAM_NAMES], dtype=torch.float32))

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, len(PARAM_NAMES))

    def set_normalization(self, mean: np.ndarray, std: np.ndarray):
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.feat_mean.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.feat_std.device).clamp_min(1e-4)
        self.feat_mean.copy_(mean_t)
        self.feat_std.copy_(std_t)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = (features.float() - self.feat_mean) / self.feat_std.clamp_min(1e-4)
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        raw = self.out_proj(self.out_norm(h))
        return self.low + (self.high - self.low) * torch.sigmoid(raw)

    @torch.no_grad()
    def predict(
        self,
        *,
        target_difficulty: float,
        audio,
        sample_rate: int = 16000,
        bpm: float = 150.0,
        duration_sec: float | None = None,
    ) -> dict[str, float]:
        was_training = self.training
        self.eval()
        try:
            if duration_sec is None:
                n_samples = audio.numel() if isinstance(audio, torch.Tensor) else len(audio)
                duration_sec = max(1.0, float(n_samples) / max(1, sample_rate))
            acoustic = extract_acoustic_summary(audio, sample_rate=sample_rate)
            feats = build_predictor_features(target_difficulty, duration_sec, bpm, acoustic)
            x = torch.from_numpy(feats).unsqueeze(0).to(self.feat_mean.device)
            pred = self.forward(x)[0].detach().cpu().tolist()
            return clamp_and_round_params(pred)
        finally:
            if was_training:
                self.train()

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {
            "version": VERSION,
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "params": list(PARAM_NAMES),
        }
        with TemporaryDirectory(dir=directory) as tmp:
            weights_tmp = Path(tmp) / "diff_params.safetensors"
            manifest_tmp = Path(tmp) / "diff_params.json"
            save_file(self.state_dict(), weights_tmp)
            manifest_tmp.write_text(json.dumps(manifest, indent=2))
            os.replace(weights_tmp, directory / "diff_params.safetensors")
            os.replace(manifest_tmp, directory / "diff_params.json")


def load_diff_params_predictor(directory, device="cpu") -> DifficultyParamsPredictor | None:
    directory = Path(directory)
    manifest_path = directory / "diff_params.json"
    weights_path = directory / "diff_params.safetensors"
    if not manifest_path.is_file() or not weights_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != VERSION:
        raise ValueError(f"Unsupported diff_params version: {manifest.get('version')}")
    predictor = DifficultyParamsPredictor(
        in_dim=int(manifest.get("in_dim", FEATURE_DIM)),
        hidden_dim=int(manifest.get("hidden_dim", 64)),
    )
    predictor.load_state_dict(load_file(weights_path))
    return predictor.to(device).eval()


class DifficultyConditioner(nn.Module):
    """Zero-init gated residual conditioning on (CS, AR, OD, HP, SliderMultiplier).

    Adds a learned per-beatmap vector to encoder hidden states. At initialization
    `gate == 0`, so the output is identical to the unmodified model.
    """

    def __init__(self, hidden_size: int, bottleneck: int = 64):
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck = bottleneck
        self.net = nn.Sequential(
            nn.Linear(len(PARAM_NAMES), bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, hidden_size),
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.gate = nn.Parameter(torch.zeros(()))

    def _residual(self, hidden: torch.Tensor, diff_params: torch.Tensor) -> torch.Tensor:
        params = diff_params.to(device=hidden.device, dtype=torch.float32)
        if params.ndim == 1:
            params = params.unsqueeze(0)
        if params.shape[0] == 1 and hidden.shape[0] > 1:
            params = params.expand(hidden.shape[0], -1)
        normed = normalize_diff_params(params)
        projected = self.norm(self.net(normed))
        return (self.gate.tanh() * projected).unsqueeze(1)

    def forward(self, hidden: torch.Tensor, diff_params: torch.Tensor | None) -> torch.Tensor:
        if diff_params is None:
            return hidden
        return hidden + self._residual(hidden, diff_params).to(hidden)

    @torch.no_grad()
    def stats(self, hidden: torch.Tensor | None = None, diff_params: torch.Tensor | None = None) -> dict[str, float]:
        entry = {
            "gate": self.gate.detach().tanh().item(),
            "proj_norm": self.net[-1].weight.detach().float().norm().item(),
        }
        if hidden is not None and diff_params is not None:
            hidden_rms = hidden.detach().float().pow(2).mean().sqrt().clamp_min(1e-8).item()
            res_rms = self._residual(hidden, diff_params).detach().float().pow(2).mean().sqrt().item()
            entry["residual_rms"] = res_rms
            entry["relative_rms"] = res_rms / hidden_rms
        return entry

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {
            "version": VERSION,
            "hidden_size": self.hidden_size,
            "bottleneck": self.bottleneck,
            "params": list(PARAM_NAMES),
        }
        with TemporaryDirectory(dir=directory) as tmp:
            weights_tmp = Path(tmp) / "diff_cond.safetensors"
            manifest_tmp = Path(tmp) / "diff_cond.json"
            save_file(self.state_dict(), weights_tmp)
            manifest_tmp.write_text(json.dumps(manifest, indent=2))
            os.replace(weights_tmp, directory / "diff_cond.safetensors")
            os.replace(manifest_tmp, directory / "diff_cond.json")


def has_diff_cond(directory) -> bool:
    directory = Path(directory)
    return (directory / "diff_cond.json").is_file() and (directory / "diff_cond.safetensors").is_file()


def load_diff_cond(model, directory, *, trainable: bool = False) -> bool:
    directory = Path(directory)
    if not has_diff_cond(directory):
        return False
    manifest = json.loads((directory / "diff_cond.json").read_text())
    if manifest.get("version") != VERSION:
        raise ValueError(f"Unsupported diff_cond version: {manifest.get('version')}")
    cond = DifficultyConditioner(
        hidden_size=int(manifest.get("hidden_size", model.config.hidden_size)),
        bottleneck=int(manifest.get("bottleneck", 64)),
    )
    cond.load_state_dict(load_file(directory / "diff_cond.safetensors"))
    if trainable:
        model.diff_cond = cond.requires_grad_(True).to(model.device)
    else:
        model.diff_cond = cond.requires_grad_(False).eval().to(model.device)
    return True


def train_diff_params_predictor(
    dataset_path: Path,
    *,
    train_end: int,
    eval_start: int = 0,
    eval_end: int = 0,
    ranked_statuses: list[int] | None = None,
    epochs: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cpu",
):
    """Train DifficultyParamsPredictor directly on MMRS/lazer beatmap metadata + audio stats."""
    import pandas as pd
    from slider import Beatmap
    from .dataset.data_utils import load_audio_file

    meta = pd.read_parquet(Path(dataset_path) / "metadata.parquet")
    if "ModeInt" in meta.columns:
        meta = meta[meta["ModeInt"] == 0]

    unique_sets = meta["BeatmapSetId"].unique()
    train_sets = set(unique_sets[:min(train_end, len(unique_sets))])
    eval_sets = set(unique_sets[eval_start:min(eval_end, len(unique_sets))]) if eval_end > eval_start else set()

    if ranked_statuses is not None:
        meta = meta[meta["Ranked"].isin(ranked_statuses)]

    needed_sets = train_sets | eval_sets
    meta = meta[meta["BeatmapSetId"].isin(needed_sets)]

    audio_cache: dict[str, tuple[np.ndarray, float]] = {}
    train_x, train_y = [], []
    eval_x, eval_y = [], []

    for _, row in meta.iterrows():
        set_id = row["BeatmapSetId"]
        folder = str(row["BeatmapSetFolder"])
        audio_path = str(Path(dataset_path) / "data" / folder / row["AudioFile"]) if folder else str(row["AudioFile"])
        bm_path = str(Path(dataset_path) / "data" / folder / row["BeatmapFile"]) if folder else str(row["BeatmapFile"])
        if not Path(audio_path).is_file() or not Path(bm_path).is_file():
            continue
        sr = float(row["DifficultyRating"])
        if not (0.5 <= sr <= 12.0):
            continue
        try:
            bm = Beatmap.from_path(bm_path)
            cs = float(bm.circle_size)
            ar = float(bm.approach_rate)
            od = float(bm.overall_difficulty)
            hp = float(bm.hp_drain_rate)
            sv = float(bm.slider_multiplier)
            # Dominant redline BPM
            redlines = [tp for tp in bm.timing_points if tp.parent is None and tp.ms_per_beat > 0]
            if redlines:
                bpms = [60000.0 / tp.ms_per_beat for tp in redlines]
                bpm = float(np.median(bpms))
            else:
                bpm = 150.0
        except Exception:
            continue

        if audio_path not in audio_cache:
            try:
                wav = load_audio_file(audio_path, 16000, 1.0, True)
                dur = max(1.0, len(wav) / 16000.0)
                acoustic = extract_acoustic_summary(wav, sample_rate=16000)
                audio_cache[audio_path] = (acoustic, dur)
            except Exception:
                continue
        acoustic, dur = audio_cache[audio_path]
        feat = build_predictor_features(sr, dur, bpm, acoustic)
        target = np.array([cs, ar, od, hp, sv], dtype=np.float32)

        if set_id in train_sets:
            train_x.append(feat)
            train_y.append(target)
        elif set_id in eval_sets:
            eval_x.append(feat)
            eval_y.append(target)

    if len(train_x) < 10:
        raise ValueError(f"Not enough beatmaps ({len(train_x)}) to train DifficultyParamsPredictor")

    x_tr = np.stack(train_x, axis=0)
    y_tr = np.stack(train_y, axis=0)
    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0)
    std = np.where(std < 1e-4, 1.0, std)

    torch.manual_seed(seed)
    predictor = DifficultyParamsPredictor(in_dim=x_tr.shape[1]).to(device)
    predictor.set_normalization(mean, std)

    # Normalize per-target loss scales so SV (std ~0.35) gets equal weight to AR/OD (std ~1.0).
    target_scales = torch.tensor([PARAM_SPECS[k][4] for k in PARAM_NAMES], device=device, dtype=torch.float32)
    x_tr_t = torch.from_numpy(x_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)

    x_ev_t = torch.from_numpy(np.stack(eval_x, axis=0)).to(device) if eval_x else None
    y_ev_t = torch.from_numpy(np.stack(eval_y, axis=0)).to(device) if eval_y else None

    opt = torch.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_loss = float("inf")
    best_state = None
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for _ in range(epochs):
        predictor.train()
        perm = torch.randperm(x_tr_t.shape[0], generator=gen).to(device)
        for i in range(0, x_tr_t.shape[0], batch_size):
            idx = perm[i:i + batch_size]
            pred = predictor(x_tr_t[idx])
            loss = nn.functional.smooth_l1_loss(pred / target_scales, y_tr_t[idx] / target_scales, beta=0.2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
            opt.step()
        sched.step()

        predictor.eval()
        with torch.no_grad():
            if x_ev_t is not None:
                ev_pred = predictor(x_ev_t)
                ev_loss = nn.functional.smooth_l1_loss(ev_pred / target_scales, y_ev_t / target_scales, beta=0.2).item()
            else:
                tr_pred = predictor(x_tr_t)
                ev_loss = nn.functional.smooth_l1_loss(tr_pred / target_scales, y_tr_t / target_scales, beta=0.2).item()
            if ev_loss < best_loss:
                best_loss = ev_loss
                best_state = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}

    if best_state is not None:
        predictor.load_state_dict(best_state)
    predictor.eval()

    with torch.no_grad():
        tr_mae = (predictor(x_tr_t) - y_tr_t).abs().mean(dim=0).cpu().tolist()
        metrics = {
            "train_maps": int(len(train_x)),
            "eval_maps": int(len(eval_x)),
            "unique_songs": int(len(audio_cache)),
            "train_mae": {k: round(v, 4) for k, v in zip(PARAM_NAMES, tr_mae)},
        }
        if x_ev_t is not None:
            ev_pred = predictor(x_ev_t)
            ev_mae = (ev_pred - y_ev_t).abs().mean(dim=0).cpu().tolist()
            defaults = torch.tensor([4.0, 9.0, 8.0, 5.0, 1.4], device=device)
            default_mae = (defaults - y_ev_t).abs().mean(dim=0).cpu().tolist()
            metrics["eval_mae"] = {k: round(v, 4) for k, v in zip(PARAM_NAMES, ev_mae)}
            metrics["default_mae"] = {k: round(v, 4) for k, v in zip(PARAM_NAMES, default_mae)}

    return predictor.cpu(), metrics
