"""Frozen 16 kHz / 44.1 kHz stereo audio feature providers and trainable V32 residual fusion."""
from collections import OrderedDict
import hashlib
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mapperatorinator.atomic_io import atomic_write, load_weights, read_manifest, save_module
from mapperatorinator.audio import load_stereo_audio_file
from mapperatorinator.conditioning.bs_roformer import (
    BS_ROFORMER_REPO,
    BS_ROFORMER_REVISION,
    SONG_STEM_FEATURE_DIM,
    STEM_FEATURE_DIM,
    TOPLINE_STEM_INDICES,
    VOCAL_STEM_INDEX,
    extract_song_stem_features,
    extract_stem_features,
    gate_vocal_states,
    load_bs_roformer_sw,
    modulate_topline_states,
    separate_16k_stems,
    separate_stereo_44k_to_16k,
)

# Checkpoints and feature layouts are part of the adapter and cache contract.
SOURCES = {
    "parakeet": ("nvidia/parakeet-ctc-0.6b", "ad09ba1cc62743fbc9814de5d2016fca9096485a", 1024),
    "muscriptor": ("MuScriptor/muscriptor-small", "8c127f603b807520fa465c838e9bfee8a91ada4e", 768),
    "stems": (BS_ROFORMER_REPO, BS_ROFORMER_REVISION, STEM_FEATURE_DIM),
    "topline": (
        f"MuScriptor/muscriptor-small+{BS_ROFORMER_REPO}",
        f"8c127f60-{BS_ROFORMER_REVISION[:8]}",
        768,
    ),
    "vocal_speech": (
        f"nvidia/parakeet-ctc-0.6b+{BS_ROFORMER_REPO}",
        f"ad09ba1c-{BS_ROFORMER_REVISION[:8]}",
        1024,
    ),
    "song_stems": (
        f"song-stereo+{BS_ROFORMER_REPO}",
        f"v2-{BS_ROFORMER_REVISION[:8]}",
        SONG_STEM_FEATURE_DIM,
    ),
    "song_topline": (
        f"song-stereo+MuScriptor/muscriptor-small+{BS_ROFORMER_REPO}",
        f"v2-8c127f60-{BS_ROFORMER_REVISION[:8]}",
        768,
    ),
    "song_vocal": (
        f"song-stereo+nvidia/parakeet-ctc-0.6b+{BS_ROFORMER_REPO}",
        f"v2-ad09ba1c-{BS_ROFORMER_REVISION[:8]}",
        1024,
    ),
}
# Encoders whose features already live on a fixed, unnormalized energy/activity scale.
UNNORMALIZED_SOURCES = frozenset({
    "stems", "topline", "vocal_speech", "song_stems", "song_topline", "song_vocal",
})
# Encoders backed by full-song 44.1 kHz stereo separation + song-wide dynamics when audio_path is available.
SONG_SOURCES = frozenset({"song_stems", "song_topline", "song_vocal"})
VERSION = 1


def parakeet(device):
    from transformers import ParakeetFeatureExtractor, ParakeetForCTC
    repo, revision, _ = SOURCES["parakeet"]
    processor = ParakeetFeatureExtractor.from_pretrained(repo, revision=revision)
    encoder = ParakeetForCTC.from_pretrained(repo, revision=revision).encoder
    encoder.requires_grad_(False).eval().to(device)

    def extract(wave):
        inputs = processor(wave.numpy(), sampling_rate=16000, return_tensors="pt")
        return encoder(**inputs.to(device)).last_hidden_state[0]
    return extract


def music_states(transcriber, wave, *, batch_size: int = 16):
    """Use contextual audio-prefix states before MuScriptor discards the prefix (batched across 5s chunks)."""
    model = transcriber._model
    provider = model.condition_provider
    raw_chunks = list(wave.split(80000))
    if not raw_chunks:
        return torch.zeros(0, model.transformer.dim, dtype=torch.float32, device=wave.device)
    lens = [len(c) for c in raw_chunks]
    padded = [F.pad(c, (0, 80000 - len(c))) for c in raw_chunks]
    bsz = max(1, int(batch_size))
    use_bf16 = wave.device.type == "cuda" and torch.cuda.is_bf16_supported()
    out_chunks = []
    for start in range(0, len(padded), bsz):
        batch_padded = padded[start:start + bsz]
        batch_lens = lens[start:start + bsz]
        conds = [transcriber._build_conditions(c[None])[0] for c in batch_padded]
        tokenized = provider.tokenize(conds)
        with torch.autocast(device_type=wave.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            tensors = provider(tokenized)
            # LMModel.forward prepends each conditioner in turn, audio last.
            prefix = torch.cat([x for x, _ in reversed(list(tensors.values()))], dim=1)
            states = model.transformer(prefix, prepend_length=prefix.size(1))
            if model.out_norm is not None:
                states = model.out_norm(states)
        states = states.float()
        for bi, orig_len in enumerate(batch_lens):
            out_chunks.append(states[bi, :(orig_len + 159) // 160])
    return torch.cat(out_chunks)


def muscriptor(device):
    from huggingface_hub import snapshot_download
    from muscriptor import TranscriptionModel
    repo, revision, _ = SOURCES["muscriptor"]
    folder = snapshot_download(repo, revision=revision, allow_patterns=["config.json", "model.safetensors"])
    model = TranscriptionModel.load_model(Path(folder) / "model.safetensors", device=device)
    model._model.requires_grad_(False).eval()
    return lambda wave: music_states(model, wave.to(device))


def _make_shared_stem_providers(device, shared):
    """Build stem-dependent providers sharing one BS-RoFormer-SW separation per audio window."""
    def get_stems(wave):
        digest = hashlib.sha256(wave.numpy().tobytes()).hexdigest()
        cached = shared.get("last_stems")
        if cached is not None and cached[0] == digest:
            return cached[1]
        if "separator" not in shared:
            repo, revision, _ = SOURCES["stems"]
            shared["separator"] = load_bs_roformer_sw(device, repo=repo, revision=revision)
        sep16 = separate_16k_stems(shared["separator"], wave)
        shared["last_stems"] = (digest, sep16)
        return sep16

    return get_stems


def stems(device, *, shared=None):
    """6-stem BS-RoFormer-SW (bass/drums/other/vocals/guitar/piano) + unnormalized dynamics."""
    get_stems = _make_shared_stem_providers(device, shared if shared is not None else {})

    def extract(wave):
        sep16 = get_stems(wave)
        return extract_stem_features(sep16, wave.to(device=sep16.device, dtype=torch.float32))

    return extract


def topline(device, *, shared=None):
    """MuScriptor transformer states on BS-RoFormer-SW topline (vocals+other+guitar+piano), loudness-modulated."""
    shared = shared if shared is not None else {}
    get_stems = _make_shared_stem_providers(device, shared)

    def extract(wave):
        if "muscriptor_fn" not in shared:
            shared["muscriptor_fn"] = muscriptor(device)
        sep16 = get_stems(wave)
        topline_wav = sep16[list(TOPLINE_STEM_INDICES)].sum(dim=0)
        states = shared["muscriptor_fn"](topline_wav.cpu())
        return modulate_topline_states(states, topline_wav)

    return extract


def vocal_speech(device, *, shared=None):
    """Parakeet Fast-Conformer states on BS-RoFormer-SW isolated vocals, activity-gated on silence."""
    shared = shared if shared is not None else {}
    get_stems = _make_shared_stem_providers(device, shared)

    def extract(wave):
        if "parakeet_fn" not in shared:
            shared["parakeet_fn"] = parakeet(device)
        sep16 = get_stems(wave)
        vocal_wav = sep16[VOCAL_STEM_INDEX]
        return _extract_vocal_states(shared["parakeet_fn"], vocal_wav)

    return extract


def _extract_vocal_states(parakeet_fn, vocal_wav: torch.Tensor, *, chunk_samples: int = 30 * 16000) -> torch.Tensor:
    """Run Parakeet in bounded-memory chunks on isolated vocals, skipping silent spans."""
    wav = vocal_wav.detach().float().cpu().reshape(-1)
    dim = SOURCES["vocal_speech"][2]
    if wav.numel() == 0:
        return torch.zeros(1, dim, dtype=torch.float32)
    chunks = []
    for chunk in wav.split(chunk_samples):
        if chunk.pow(2).mean().sqrt().item() < 0.005:
            expected_t = max(1, (chunk.numel() + 1279) // 1280)
            chunks.append(torch.zeros(expected_t, dim, dtype=torch.float32))
        else:
            states = parakeet_fn(chunk)
            chunks.append(gate_vocal_states(states, chunk.to(states.device)).cpu())
    return torch.cat(chunks, dim=0).contiguous()


def _extract_song_stems_and_mix(device, shared, audio_path: str, speed: float):
    """Separate a full 44.1 kHz stereo audio file once per (audio_path, speed) and reuse across song sources."""
    key = (str(Path(audio_path).resolve()), round(float(speed), 5))
    cached = shared.get("last_song_stems")
    if cached is not None and cached[0] == key:
        return cached[1]
    if "separator" not in shared:
        repo, revision, _ = SOURCES["stems"]
        shared["separator"] = load_bs_roformer_sw(device, repo=repo, revision=revision)
    stereo_44k = torch.from_numpy(
        load_stereo_audio_file(audio_path, sample_rate=shared["separator"].sample_rate, speed=float(speed), normalize=True)
    )
    sep16, mix16 = separate_stereo_44k_to_16k(shared["separator"], stereo_44k, target_sample_rate=16000)
    shared["last_song_stems"] = (key, (sep16, mix16))
    return sep16, mix16


def _extract_song_feature_track(name: str, device, shared, audio_path: str, speed: float) -> tuple[torch.Tensor, float]:
    """Extract a full-song feature tensor `(T_song, D)` and its duration in ms."""
    if name in ("muscriptor", "parakeet"):
        # Reuse cached mix16 from BS-RoFormer if already separated for this song; else load 16k mono directly.
        key = (str(Path(audio_path).resolve()), round(float(speed), 5))
        cached = shared.get("last_song_stems")
        if cached is not None and cached[0] == key:
            mix16 = cached[1][1]
        else:
            from mapperatorinator.audio import load_audio_file
            mix16 = torch.from_numpy(load_audio_file(audio_path, sample_rate=16000, speed=float(speed), normalize=True))
        duration_ms = float(mix16.numel()) * 1000.0 / 16000.0
        if name == "muscriptor":
            if "muscriptor_fn" not in shared:
                shared["muscriptor_fn"] = muscriptor(device)
            feats = shared["muscriptor_fn"](mix16).cpu()
        else:
            if "parakeet_fn" not in shared:
                shared["parakeet_fn"] = parakeet(device)
            chunks = [shared["parakeet_fn"](c).cpu() for c in mix16.split(30 * 16000)]
            feats = torch.cat(chunks, dim=0)
        return feats.float().contiguous(), duration_ms

    sep16, mix16 = _extract_song_stems_and_mix(device, shared, audio_path, speed)
    duration_ms = float(mix16.numel()) * 1000.0 / 16000.0
    if name == "song_stems":
        feats = extract_song_stem_features(sep16.to(device), mix16.to(device)).cpu()
    elif name == "stems":
        feats = extract_stem_features(sep16.to(device), mix16.to(device)).cpu()
    elif name in ("song_topline", "topline"):
        if "muscriptor_fn" not in shared:
            shared["muscriptor_fn"] = muscriptor(device)
        topline_wav = sep16[list(TOPLINE_STEM_INDICES)].sum(dim=0)
        states = shared["muscriptor_fn"](topline_wav)
        feats = modulate_topline_states(states, topline_wav.to(states.device)).cpu()
    elif name in ("song_vocal", "vocal_speech"):
        if "parakeet_fn" not in shared:
            shared["parakeet_fn"] = parakeet(device)
        feats = _extract_vocal_states(shared["parakeet_fn"], sep16[VOCAL_STEM_INDEX]).cpu()
    else:
        raise ValueError(f"Unknown song-level auxiliary encoder: {name}")
    return feats.float().contiguous(), duration_ms


def slice_song_track(
    track,
    song_duration_ms: float,
    start_ms: float,
    window_samples: int,
    *,
    sample_rate: int = 16000,
) -> torch.Tensor:
    """Slice a fixed-length window out of a full-song feature track `(T_song, D)`.

    `track` is a tensor or a safetensors slice; only the window's frames are read from the latter.
    """
    t_song, dim = track.shape if isinstance(track, torch.Tensor) else track.get_shape()
    if t_song == 0 or song_duration_ms <= 0.0:
        return torch.zeros(1, dim, dtype=torch.float32)
    fps = t_song / (song_duration_ms / 1000.0)
    win_dur_s = float(window_samples) / float(sample_rate)
    expected = max(1, int(round(win_dur_s * fps)))
    start_idx = int(round((float(start_ms) / 1000.0) * fps))
    end_idx = start_idx + expected

    pad_left = max(0, -start_idx)
    pad_right = max(0, end_idx - t_song)
    lo = max(0, start_idx)
    hi = min(t_song, end_idx)
    if lo >= hi:
        return torch.zeros(expected, dim, dtype=torch.float32)
    chunk = track[lo:hi].float()
    if pad_left > 0 or pad_right > 0:
        chunk = F.pad(chunk, (0, 0, pad_left, pad_right))
    if chunk.shape[0] != expected:
        if chunk.shape[0] > expected:
            chunk = chunk[:expected]
        else:
            chunk = F.pad(chunk, (0, 0, 0, expected - chunk.shape[0]))
    return chunk.contiguous()


def _file_digest(audio_path: str, speed: float) -> str:
    h = hashlib.sha256()
    with open(audio_path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    h.update(f":speed={float(speed):.5f}".encode("ascii"))
    return h.hexdigest()


def rms(x):
    return x.detach().float().pow(2).mean().sqrt()


class Features:
    """Load frozen models lazily. A warm cache needs no auxiliary model memory."""
    def __init__(self, names, directory=None, *, require_cached=False, song_cache_bytes=2 << 30):
        self.names = tuple(names)
        self.directory = Path(directory) if directory else None
        self.require_cached = require_cached
        self.providers = {}
        self._shared = {}
        # Full-song tracks, held in memory only when there is no cache directory to read windows from.
        self._song_lru: OrderedDict[tuple[str, str, float], tuple[torch.Tensor, float]] = OrderedDict()
        self._song_cache_bytes = int(song_cache_bytes)
        self._file_digests: dict[tuple[str, float], str] = {}

    def _song_path(self, name: str, digest: str) -> Path:
        # Full-song tracks of window-level encoders get their own folder, apart from their per-window caches.
        prefix = f"v{VERSION}" if name in SONG_SOURCES else f"v{VERSION}-song"
        return self.directory / f"{prefix}-{name}-{SOURCES[name][1]}" / f"{digest}.safetensors"

    def _window_path(self, name: str, digest: str) -> Path:
        path = self.directory / f"v{VERSION}-{name}-{SOURCES[name][1]}" / f"{digest}.safetensors"
        if not path.is_file():
            # Per-window features were briefly written to the full-song folder; keep reading those.
            misplaced = self._song_path(name, digest)
            if misplaced.is_file():
                return misplaced
        return path

    def _extract_song_track(self, name: str, audio_path: str, speed: float, device) -> tuple[torch.Tensor, float]:
        with torch.random.fork_rng(devices=[]):
            with torch.autocast(device_type=device.type, enabled=False):
                track, duration_ms = _extract_song_feature_track(name, device, self._shared, audio_path, speed)
        if track.ndim != 2 or not len(track) or track.size(1) != SOURCES[name][2] or not track.isfinite().all():
            raise ValueError(f"Invalid {name} song features")
        return track, duration_ms

    def _get_song_track(self, name: str, audio_path: str, speed: float, device) -> tuple[torch.Tensor, float]:
        """Full-song track from memory, extracting it on a miss."""
        key = (name, audio_path, speed)
        if key in self._song_lru:
            self._song_lru.move_to_end(key)
            return self._song_lru[key]
        if self.require_cached:
            raise FileNotFoundError(f"Missing {name} song features: no cache directory")
        self._song_lru[key] = self._extract_song_track(name, audio_path, speed, device)
        # Always keep room for every encoder of the current song: re-extracting costs far more than the memory.
        used = sum(track.nbytes for track, _ in self._song_lru.values())
        while used > self._song_cache_bytes and len(self._song_lru) > len(self.names):
            _, (evicted, _) = self._song_lru.popitem(last=False)
            used -= evicted.nbytes
        return self._song_lru[key]

    def _song_window(self, name, audio_path, speed, start_ms, window_samples, sample_rate, device) -> torch.Tensor:
        """One window of a full-song track, read straight from the cache file when there is one."""
        resolved = str(Path(audio_path).resolve())
        speed = round(float(speed), 5)
        if self.directory is None:
            track, duration_ms = self._get_song_track(name, resolved, speed, device)
            return slice_song_track(track, duration_ms, start_ms, window_samples, sample_rate=sample_rate)

        digest = self._file_digests.get((resolved, speed))
        if digest is None:
            digest = self._file_digests[resolved, speed] = _file_digest(resolved, speed)
        path = self._song_path(name, digest)
        if not path.is_file():
            if self.require_cached:
                raise FileNotFoundError(f"Missing {name} song features: {path}")
            track, duration_ms = self._extract_song_track(name, resolved, speed, device)
            tensors = {
                "features": track.to(torch.bfloat16),
                "duration_ms": torch.tensor([duration_ms], dtype=torch.float64),
            }
            atomic_write(path, lambda temp: save_file(tensors, temp))
        with safe_open(path, "pt") as cached:
            window = slice_song_track(
                cached.get_slice("features"),
                float(cached.get_tensor("duration_ms").item()),
                start_ms,
                window_samples,
                sample_rate=sample_rate,
            )
        if window.size(1) != SOURCES[name][2] or not window.isfinite().all():
            raise ValueError(f"Invalid {name} song features: {path}")
        return window

    @torch.no_grad()
    def one(self, name, wave, device):
        path = None
        if self.directory:
            digest = hashlib.sha256(wave.numpy().tobytes()).hexdigest()
            path = self._window_path(name, digest)
        if path and path.is_file():
            value = load_file(path)["features"].float()
        else:
            if self.require_cached:
                raise FileNotFoundError(f"Missing {name} features: {path}")
            if name not in self.providers:
                # Initializing an encoder should not alter training data augmentation.
                with torch.random.fork_rng(devices=[]):
                    if name == "parakeet":
                        if "parakeet_fn" not in self._shared:
                            self._shared["parakeet_fn"] = parakeet(device)
                        fn = self._shared["parakeet_fn"]
                    elif name == "muscriptor":
                        if "muscriptor_fn" not in self._shared:
                            self._shared["muscriptor_fn"] = muscriptor(device)
                        fn = self._shared["muscriptor_fn"]
                    elif name == "stems":
                        fn = stems(device, shared=self._shared)
                    elif name == "song_stems":
                        get_stems = _make_shared_stem_providers(device, self._shared)
                        fn = lambda w, gs=get_stems: extract_song_stem_features(
                            gs(w), w.to(device=gs(w).device, dtype=torch.float32)
                        )
                    elif name in ("topline", "song_topline"):
                        fn = topline(device, shared=self._shared)
                    elif name in ("vocal_speech", "song_vocal"):
                        fn = vocal_speech(device, shared=self._shared)
                    else:
                        raise ValueError(f"Unknown auxiliary encoder: {name}")
                    self.providers[name] = fn
            with torch.autocast(device_type=device.type, enabled=False):
                value = self.providers[name](wave).float().cpu().contiguous()
            if path:
                atomic_write(path, lambda temp: save_file({"features": value}, temp))
        if value.ndim != 2 or not len(value) or value.size(1) != SOURCES[name][2] or not value.isfinite().all():
            raise ValueError(f"Invalid {name} features")
        return value

    def __call__(self, frames, *, audio_paths=None, window_starts_ms=None, audio_speeds=None, sample_rate=16000):
        waves = frames.detach().cpu().float().contiguous()
        n_batch = waves.shape[0]
        if audio_paths is not None and isinstance(audio_paths, (str, Path)):
            audio_paths = [str(audio_paths)] * n_batch
        if window_starts_ms is not None and isinstance(window_starts_ms, torch.Tensor):
            starts = window_starts_ms.detach().cpu().reshape(-1).tolist()
        elif window_starts_ms is not None:
            starts = list(window_starts_ms)
        else:
            starts = None
        if audio_speeds is not None and isinstance(audio_speeds, torch.Tensor):
            speeds = audio_speeds.detach().cpu().reshape(-1).tolist()
        elif audio_speeds is not None:
            speeds = list(audio_speeds)
        else:
            speeds = [1.0] * n_batch

        # Process stem-backed sources before mix-only sources so mix16 from BS-RoFormer is reused when both are active.
        stem_first = sorted(
            self.names,
            key=lambda n: 0 if n in ("stems", "topline", "vocal_speech", "song_stems", "song_topline", "song_vocal") else 1,
        )
        per_name = {name: [] for name in self.names}
        for idx, wave in enumerate(waves):
            apath = audio_paths[idx] if (audio_paths is not None and idx < len(audio_paths)) else None
            has_song_file = bool(apath) and Path(apath).is_file() and starts is not None and idx < len(starts)
            for name in stem_first:
                if has_song_file and name not in self.providers:
                    per_name[name].append(
                        self._song_window(
                            name, apath, speeds[idx], starts[idx], wave.numel(), sample_rate, frames.device
                        )
                    )
                else:
                    per_name[name].append(self.one(name, wave, frames.device))
        return {name: torch.stack(items).to(frames.device) for name, items in per_name.items()}


def _make_projection(in_dim, width, proj_type="linear"):
    if proj_type == "linear":
        return nn.Linear(in_dim, width, bias=False)
    if proj_type in ("mlp", "temporal"):
        return nn.Sequential(
            nn.Linear(in_dim, width, bias=False),
            nn.GELU(),
            nn.Linear(width, width, bias=False),
        )
    raise ValueError(f"Unsupported fusion projection type: {proj_type}")


class FrameGate(nn.Module):
    """Per-frame, per-channel dynamic gate conditioned on [base_hidden, aux_proj].

    Zero-initialized output layer yields ``2 * sigmoid(0) == 1.0`` everywhere at step 0,
    so upgrading an existing checkpoint preserves its exact outputs before fine-tuning.
    """

    def __init__(self, width: int, bottleneck: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width * 2, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, width),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base_normed: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.sigmoid(self.net(torch.cat((base_normed, proj), dim=-1)))


class TemporalMixer(nn.Module):
    """Lightweight Conformer-style temporal adapter (depthwise conv + self-attention) on fused encoder states."""

    def __init__(self, width: int, kernel_size: int = 7):
        super().__init__()
        self.width = int(width)
        self.num_heads = next(h for h in (8, 4, 2, 1) if self.width % h == 0)
        self.head_dim = self.width // self.num_heads

        self.norm1 = nn.LayerNorm(self.width)
        self.dw_conv = nn.Conv1d(
            self.width, self.width, kernel_size=kernel_size, padding=kernel_size // 2, groups=self.width
        )
        self.pw_proj = nn.Linear(self.width, self.width)

        self.norm2 = nn.LayerNorm(self.width)
        self.qkv = nn.Linear(self.width, self.width * 3, bias=False)
        self.attn_out = nn.Linear(self.width, self.width, bias=False)
        self.out_norm = nn.LayerNorm(self.width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local onset & envelope refinement via depthwise 1D convolution.
        h = self.norm1(x)
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        x = x + self.pw_proj(F.silu(h))

        # Global sequence self-attention across the full 16.4s window.
        h = self.norm2(x)
        b, t, d = h.shape
        q, k, v = self.qkv(h).reshape(b, t, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, t, d)
        x = x + self.attn_out(attn)
        return self.out_norm(x)


class Fusion(nn.Module):
    def __init__(self, names, width, proj_type="linear"):
        super().__init__()
        self.width = int(width)
        self.proj_type = proj_type
        self.projections = nn.ModuleDict({n: _make_projection(SOURCES[n][2], self.width, proj_type) for n in names})
        self.gates = nn.ParameterDict({n: nn.Parameter(torch.zeros(())) for n in names})
        if proj_type == "temporal":
            self.frame_gates = nn.ModuleDict({n: FrameGate(self.width) for n in names})
            self.temporal_block = TemporalMixer(self.width)
            self.temporal_gate = nn.Parameter(torch.zeros(()))
        else:
            self.frame_gates = None
            self.temporal_block = None
            self.temporal_gate = None

    def enable_temporal(self):
        """Upgrade a linear/mlp Fusion in place with zero-init per-frame gates and a temporal mixer."""
        if self.proj_type == "temporal":
            return
        ref = next(self.parameters(), None)
        to = {} if ref is None else {"device": ref.device, "dtype": ref.dtype}
        self.proj_type = "temporal"
        self.frame_gates = nn.ModuleDict({n: FrameGate(self.width).to(**to) for n in self.projections})
        self.temporal_block = TemporalMixer(self.width).to(**to)
        self.temporal_gate = nn.Parameter(torch.zeros((), **to))

    def add_source(self, name):
        """Attach a new zero-init auxiliary encoder branch alongside existing trained branches."""
        if name not in SOURCES:
            raise ValueError(f"Unknown auxiliary encoder: {name}")
        if name in self.projections:
            return
        ref = next(self.parameters(), None)
        to = {} if ref is None else {"device": ref.device, "dtype": ref.dtype}
        self.projections[name] = _make_projection(SOURCES[name][2], self.width, self.proj_type).to(**to)
        self.gates[name] = nn.Parameter(torch.zeros((), **to))
        if self.frame_gates is not None:
            self.frame_gates[name] = FrameGate(self.width).to(**to)

    def _residual(self, name, hidden, features, *, base_normed=None):
        projection = self.projections[name]
        ref_param = next(projection.parameters())
        x = features[name].to(ref_param)
        if name not in UNNORMALIZED_SOURCES:
            x = F.layer_norm(x, (x.size(-1),))
        x = F.interpolate(x.transpose(1, 2), size=hidden.size(1), mode="linear", align_corners=False)
        proj = projection(x.transpose(1, 2))
        if self.frame_gates is not None and name in self.frame_gates:
            if base_normed is None:
                base_normed = F.layer_norm(hidden.to(ref_param), (hidden.size(-1),))
            proj = proj * self.frame_gates[name](base_normed, proj)
        return self.gates[name].tanh() * proj

    def _active(self, active):
        names = list(self.projections) if active is None else list(active)
        for name in names:
            if name not in self.projections:
                raise KeyError(f"Unknown auxiliary encoder for fusion: {name}")
        return names

    def forward(self, hidden, features, active=None):
        active_names = self._active(active)
        if not active_names:
            return hidden
        base_normed = None
        if self.frame_gates is not None:
            ref_param = next(self.parameters())
            base_normed = F.layer_norm(hidden.to(ref_param), (hidden.size(-1),))
        out = hidden
        for name in active_names:
            out = out + self._residual(name, hidden, features, base_normed=base_normed).to(hidden)
        if self.temporal_block is not None and self.temporal_gate is not None:
            ref_param = next(self.temporal_block.parameters())
            out = out + (self.temporal_gate.tanh() * self.temporal_block(out.to(ref_param))).to(hidden)
        return out

    @torch.no_grad()
    def stats(self, hidden=None, features=None, active=None):
        hidden_rms = rms(hidden).clamp_min(1e-8).item() if hidden is not None else None
        active_names = self._active(active)
        base_normed = None
        if hidden is not None and self.frame_gates is not None:
            ref_param = next(self.parameters())
            base_normed = F.layer_norm(hidden.to(ref_param), (hidden.size(-1),))
        result = {}
        pre_temporal = hidden
        for name in active_names:
            params = list(self.projections[name].parameters())
            if self.frame_gates is not None and name in self.frame_gates:
                params.extend(self.frame_gates[name].parameters())
            proj_norm = sum(p.detach().float().pow(2).sum().item() for p in params) ** 0.5
            entry = {
                "gate": self.gates[name].detach().tanh().item(),
                "proj_norm": proj_norm,
            }
            if hidden is not None and features is not None and name in features:
                res = self._residual(name, hidden, features, base_normed=base_normed)
                pre_temporal = pre_temporal + res.to(hidden)
                residual_rms = rms(res).item()
                entry["residual_rms"] = residual_rms
                entry["relative_rms"] = residual_rms / hidden_rms
            result[name] = entry
        if self.temporal_block is not None and self.temporal_gate is not None and active_names:
            t_norm = sum(p.detach().float().pow(2).sum().item() for p in self.temporal_block.parameters()) ** 0.5
            t_entry = {
                "gate": self.temporal_gate.detach().tanh().item(),
                "proj_norm": t_norm,
            }
            if pre_temporal is not None and features is not None:
                ref_param = next(self.temporal_block.parameters())
                t_res = self.temporal_gate.tanh() * self.temporal_block(pre_temporal.to(ref_param))
                t_rms = rms(t_res).item()
                t_entry["residual_rms"] = t_rms
                t_entry["relative_rms"] = t_rms / hidden_rms
            result["temporal"] = t_entry
        return result

    def save(self, directory):
        save_module(self, directory, "fusion", {
            "version": VERSION,
            "proj_type": self.proj_type,
            "sources": {n: list(SOURCES[n]) for n in self.projections},
        })


def _read_fusion_manifest(directory):
    manifest = read_manifest(directory, "fusion")
    if manifest is None:
        return None
    sources = manifest["sources"]
    if manifest["version"] != VERSION or any(sources[n] != list(SOURCES[n]) for n in sources):
        raise ValueError("Incompatible auxiliary encoder versions")
    return manifest


def read_fusion_sources(directory):
    manifest = _read_fusion_manifest(directory)
    return None if manifest is None else list(manifest["sources"])


def load_fusion(model, directory, *, trainable=False):
    manifest = _read_fusion_manifest(directory)
    if manifest is None:
        raise FileNotFoundError(f"Missing fusion.json in {directory}")
    fusion = Fusion(list(manifest["sources"]), model.config.hidden_size, proj_type=manifest.get("proj_type", "linear"))
    fusion.load_state_dict(load_weights(directory, "fusion"))
    names = list(manifest["sources"])
    if trainable:
        model.audio_fusion = fusion.requires_grad_(True).to(model.device)
    else:
        model.audio_fusion = fusion.requires_grad_(False).eval().to(model.device)
        model.audio_features = Features(names, os.getenv("MAPPER_FEATURE_CACHE"))
