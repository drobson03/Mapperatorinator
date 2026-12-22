"""Pure-PyTorch 6-stem BS-RoFormer-SW loader and unnormalized stem+dynamics feature extractor.

Loads the pinned float16 safetensors conversion of BS-RoFormer-SW (`lumabeat/bs-roformer-sw`),
which separates 44.1 kHz stereo audio into 6 stems in order:
    ("bass", "drums", "other", "vocals", "guitar", "piano")
with zero external dependencies beyond PyTorch, torchaudio, einops, safetensors, and huggingface_hub.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from einops import rearrange
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

BS_ROFORMER_REPO = "lumabeat/bs-roformer-sw"
BS_ROFORMER_REVISION = "24f22b26c5adbbef20883f38854e8cefeee0f790"
STEM_NAMES = ("bass", "drums", "other", "vocals", "guitar", "piano")
TOPLINE_STEM_INDICES = (2, 3, 4, 5)  # other (sax/synths/leads), vocals, guitar, piano (strips bass & drums)
VOCAL_STEM_INDEX = 3
STEM_MEL_BINS = 38
STEM_DYN_DIMS = 4
MIX_DYN_DIMS = 4
STEM_FEATURE_DIM = len(STEM_NAMES) * (STEM_MEL_BINS + STEM_DYN_DIMS) + MIX_DYN_DIMS  # 6*42 + 4 = 256
SONG_DYN_DIMS = 4
SONG_STEM_FEATURE_DIM = STEM_FEATURE_DIM + SONG_DYN_DIMS  # 260 (adds song-level macro dynamics)


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class RotaryEmbedding(nn.Module):
    """Interleaved RoPE matching lucidrains' rotary-embedding-torch defaults."""

    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _freqs(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq.to(device))
        freqs = torch.repeat_interleave(freqs, 2, dim=-1)
        return freqs.cos().to(dtype), freqs.sin().to(dtype)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(*x.shape[:-1], -1, 2)
        x1, x2 = x.unbind(dim=-1)
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def rotate_queries_or_keys(self, x: torch.Tensor) -> torch.Tensor:
        cos, sin = self._freqs(x.shape[-2], x.device, x.dtype)
        return x * cos + self._rotate_half(x) * sin


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        rotary_embed: RotaryEmbedding | None = None,
    ):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        dim_inner = heads * dim_head
        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        if self.rotary_embed is not None:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        dim_head: int = 64,
        heads: int = 8,
        ff_mult: int = 4,
        rotary_embed: RotaryEmbedding | None = None,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                Attention(dim=dim, heads=heads, dim_head=dim_head, rotary_embed=rotary_embed),
                FeedForward(dim=dim, mult=ff_mult),
            ])
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class BandSplit(nn.Module):
    def __init__(self, dim: int, dim_inputs: tuple[int, ...]):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = nn.ModuleList([
            nn.Sequential(RMSNorm(dim_in), nn.Linear(dim_in, dim))
            for dim_in in dim_inputs
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x.split(self.dim_inputs, dim=-1)
        outs = [to_feat(chunk) for chunk, to_feat in zip(xs, self.to_features)]
        return torch.stack(outs, dim=-2)


def _mask_mlp(dim_in: int, dim_out: int, dim_hidden: int, depth: int = 2) -> nn.Sequential:
    dims = (dim_in, *((dim_hidden,) * (depth - 1)), dim_out)
    layers: list[nn.Module] = []
    for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(d_in, d_out))
        if idx < len(dims) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class MaskEstimator(nn.Module):
    def __init__(self, dim: int, dim_inputs: tuple[int, ...], depth: int = 2, mlp_expansion_factor: int = 4):
        super().__init__()
        dim_hidden = dim * mlp_expansion_factor
        self.to_freqs = nn.ModuleList([
            nn.Sequential(_mask_mlp(dim, dim_in * 2, dim_hidden=dim_hidden, depth=depth), nn.GLU(dim=-1))
            for dim_in in dim_inputs
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x.unbind(dim=-2)
        outs = [to_freq(band) for band, to_freq in zip(xs, self.to_freqs)]
        return torch.cat(outs, dim=-1)


class BSRoformer(nn.Module):
    """Band-Split RoFormer for multi-stem stereo music source separation."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        self.dim = int(config["dim"])
        self.depth = int(config["depth"])
        self.stereo = bool(config.get("stereo", True))
        self.audio_channels = 2 if self.stereo else 1
        self.num_stems = int(config["num_stems"])
        self.instruments = tuple(config.get("instruments", STEM_NAMES))
        self.sample_rate = int(config.get("sample_rate", 44100))
        self.chunk_size = int(config.get("chunk_size", 588800))
        self.num_overlap = int(config.get("num_overlap", 2))
        self.stft_n_fft = int(config.get("stft_n_fft", 2048))
        self.stft_hop_length = int(config.get("stft_hop_length", 512))
        self.stft_win_length = int(config.get("stft_win_length", 2048))
        self.stft_normalized = bool(config.get("stft_normalized", False))
        self.zero_dc = bool(config.get("zero_dc", True))

        freqs_per_bands = tuple(int(v) for v in config["freqs_per_bands"])
        expected_bins = self.stft_n_fft // 2 + 1
        if sum(freqs_per_bands) != expected_bins:
            raise ValueError(f"freqs_per_bands sums to {sum(freqs_per_bands)}, expected {expected_bins}")
        dim_inputs = tuple(f * self.audio_channels * 2 for f in freqs_per_bands)

        dim_head = int(config.get("dim_head", 64))
        heads = int(config.get("heads", 8))
        ff_mult = int(config.get("mlp_expansion_factor", 4))
        theta = float(config.get("rotary_base", 10000.0))
        time_depth = int(config.get("time_transformer_depth", 1))
        freq_depth = int(config.get("freq_transformer_depth", 1))
        mask_depth = int(config.get("mask_estimator_depth", 2))

        self.band_split = BandSplit(self.dim, dim_inputs)
        time_rotary = RotaryEmbedding(dim=dim_head, theta=theta)
        freq_rotary = RotaryEmbedding(dim=dim_head, theta=theta)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                Transformer(self.dim, time_depth, dim_head=dim_head, heads=heads, ff_mult=ff_mult, rotary_embed=time_rotary),
                Transformer(self.dim, freq_depth, dim_head=dim_head, heads=heads, ff_mult=ff_mult, rotary_embed=freq_rotary),
            ])
            for _ in range(self.depth)
        ])
        self.final_norm = RMSNorm(self.dim)
        self.mask_estimators = nn.ModuleList([
            MaskEstimator(self.dim, dim_inputs, depth=mask_depth, mlp_expansion_factor=ff_mult)
            for _ in range(self.num_stems)
        ])
        self.register_buffer("stft_window", torch.hann_window(self.stft_win_length), persistent=False)

    def forward_chunk(self, raw_audio: torch.Tensor) -> torch.Tensor:
        """Separate a single stereo chunk `(B, C, L)` -> `(B, num_stems, C, L)`."""
        if raw_audio.ndim == 2:
            raw_audio = raw_audio.unsqueeze(0)
        b, c, length = raw_audio.shape
        if c != self.audio_channels:
            raise ValueError(f"Expected {self.audio_channels} audio channels, got {c}")

        window = self.stft_window.to(device=raw_audio.device, dtype=torch.float32)
        flat = raw_audio.reshape(b * c, length).float()
        stft_complex = torch.stft(
            flat,
            n_fft=self.stft_n_fft,
            hop_length=self.stft_hop_length,
            win_length=self.stft_win_length,
            window=window,
            normalized=self.stft_normalized,
            return_complex=True,
        )
        if self.zero_dc:
            stft_complex[:, 0, :] = 0

        # (B, C, F, T, 2) -> (B, F*C, T, 2) -> (B, T, F*C*2)
        stft_real = torch.view_as_real(stft_complex).reshape(b, c, stft_complex.shape[1], stft_complex.shape[2], 2)
        stft_fc = rearrange(stft_real, "b s f t r -> b (f s) t r")
        x = rearrange(stft_fc, "b fs t r -> b t (fs r)")

        model_dtype = self.final_norm.gamma.dtype
        x = self.band_split(x.to(model_dtype))
        for time_transformer, freq_transformer in self.layers:
            b_, t_, f_, d_ = x.shape
            x = rearrange(x, "b t f d -> (b f) t d")
            x = time_transformer(x)
            x = rearrange(x, "(b f) t d -> (b t) f d", b=b_, f=f_)
            x = freq_transformer(x)
            x = rearrange(x, "(b t) f d -> b t f d", b=b_, t=t_)
        x = self.final_norm(x)

        masks = torch.stack([est(x) for est in self.mask_estimators], dim=1)  # (B, N, T, F*C*2)
        masks = rearrange(masks.float(), "b n t (fs r) -> b n fs t r", r=2)
        masked = torch.view_as_complex(stft_fc.unsqueeze(1).contiguous()) * torch.view_as_complex(masks.contiguous())
        masked = rearrange(masked, "b n (f s) t -> (b n s) f t", s=c)
        if self.zero_dc:
            masked[:, 0, :] = 0
        recon = torch.istft(
            masked,
            n_fft=self.stft_n_fft,
            hop_length=self.stft_hop_length,
            win_length=self.stft_win_length,
            window=window,
            normalized=self.stft_normalized,
            length=length,
        )
        return recon.reshape(b, self.num_stems, c, length)

    @torch.no_grad()
    def separate(
        self,
        stereo_44k: torch.Tensor,
        *,
        overlap: int | None = None,
        chunk_batch_size: int = 4,
    ) -> torch.Tensor:
        """Overlap-add separation of arbitrary-length stereo 44.1 kHz audio `(2, L)` -> `(6, 2, L)`."""
        if stereo_44k.ndim != 2 or stereo_44k.shape[0] != self.audio_channels:
            raise ValueError(f"Expected shape ({self.audio_channels}, L), got {tuple(stereo_44k.shape)}")
        length = stereo_44k.shape[1]
        chunk = self.chunk_size
        ov = max(1, int(overlap if overlap is not None else self.num_overlap))
        step = max(1, chunk // ov)
        device = self.final_norm.gamma.device

        if length <= chunk:
            pad = chunk - length
            padded = F.pad(stereo_44k, (0, pad)).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = self.forward_chunk(padded)[0, :, :, :length]
            return out.float()

        # Triangular fade window to suppress chunk boundary seams.
        fade = max(1, chunk // 10)
        win = torch.ones(chunk, dtype=torch.float32, device=device)
        ramp = torch.linspace(0.0, 1.0, fade, dtype=torch.float32, device=device)
        win[:fade] = ramp
        win[-fade:] = ramp.flip(0)

        acc = torch.zeros(self.num_stems, self.audio_channels, length, dtype=torch.float32, device=device)
        weight = torch.zeros(length, dtype=torch.float32, device=device)

        # Evenly distribute chunks across [0, length - chunk] to avoid redundant near-duplicate tail chunks.
        span = length - chunk
        if ov >= 2 and span <= chunk - fade:
            starts = [0, span]
        else:
            n_steps = max(1, math.ceil(span / step))
            starts = sorted({int(round(i * span / n_steps)) for i in range(n_steps + 1)})

        bsz = max(1, int(chunk_batch_size))
        for b_idx in range(0, len(starts), bsz):
            batch_starts = starts[b_idx:b_idx + bsz]
            segs = []
            lens = []
            for start in batch_starts:
                end = min(length, start + chunk)
                seg = stereo_44k[:, start:end]
                pad = chunk - seg.shape[1]
                if pad > 0:
                    seg = F.pad(seg, (0, pad))
                segs.append(seg)
                lens.append(end - start)
            batch_tensor = torch.stack(segs, dim=0).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                ests = self.forward_chunk(batch_tensor).float()
            for idx, (start, seg_len) in enumerate(zip(batch_starts, lens)):
                end = start + seg_len
                w = win[:seg_len]
                if start == 0:
                    w = w.clone()
                    w[:min(fade, len(w))] = 1.0
                if end == length:
                    w = w.clone()
                    w[-min(fade, len(w)):] = 1.0
                acc[:, :, start:end] += ests[idx, :, :, :seg_len] * w[None, None, :]
                weight[start:end] += w

        return acc / weight.clamp_min(1e-6)[None, None, :]


def load_bs_roformer_sw(
    device: str | torch.device = "cuda",
    *,
    repo: str = BS_ROFORMER_REPO,
    revision: str = BS_ROFORMER_REVISION,
) -> BSRoformer:
    """Download (if needed) and load the pinned BS-RoFormer-SW 6-stem checkpoint."""
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(repo, "bs_roformer_sw_config.json", revision=revision)
    weights_path = hf_hub_download(repo, "bs_roformer_sw.safetensors", revision=revision)
    config = json.loads(Path(cfg_path).read_text())
    model = BSRoformer(config)
    state = load_file(weights_path)
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"BS-RoFormer-SW state mismatch: missing={missing}, unexpected={unexpected}")
    device = torch.device(device)
    if device.type == "cuda":
        model = model.half()
    return model.requires_grad_(False).eval().to(device)


def extract_stem_features(
    stems_16k: torch.Tensor,
    mix_16k: torch.Tensor,
    *,
    sample_rate: int = 16000,
    hop_length: int = 160,
    n_fft: int = 512,
    n_mels: int = STEM_MEL_BINS,
) -> torch.Tensor:
    """Convert 6 mono 16 kHz stems `(6, L)` + mix `(L,)` into unnormalized 100 Hz `(T, 256)` features.

    Unlike Parakeet (per-window z-score) or MuScriptor (5s chunk LayerNorm), this uses a FIXED
    log-energy reference scale so quiet verses and loud choruses retain true loudness contrast,
    while explicit stem-dominance ratios highlight vocals, sax/leads (`other`), guitar, piano,
    drums, and bass independently.
    """
    import torchaudio

    device = stems_16k.device
    stems = stems_16k.float()
    mix = mix_16k.float()
    if stems.ndim != 2 or stems.shape[0] != len(STEM_NAMES):
        raise ValueError(f"Expected ({len(STEM_NAMES)}, L) stems, got {tuple(stems.shape)}")

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=hop_length,
        f_min=30.0,
        f_max=sample_rate / 2.0,
        n_mels=n_mels,
        power=2.0,
        center=True,
    ).to(device)

    # Unnormalized log-mel with fixed gain floor (preserves true verse-vs-chorus loudness).
    stem_mel = mel_transform(stems)  # (6, M, T)
    stem_log_mel = torch.log1p(stem_mel * 50.0) / 5.0  # roughly [0, ~2.5], fixed scale

    # Frame-aligned RMS energy per stem and for the mix.
    t_frames = stem_mel.shape[-1]
    mix_mel = mel_transform(mix.unsqueeze(0))[0]  # (M, T)
    stem_power = stem_mel.mean(dim=1)  # (6, T)
    stem_rms = stem_power.clamp_min(1e-10).sqrt()
    mix_power = mix_mel.mean(dim=0)  # (T,)
    mix_rms = mix_power.clamp_min(1e-10).sqrt()

    # 1. Fixed-scale log RMS (unnormalized loudness)
    stem_log_rms = (torch.log1p(stem_rms * 50.0) / 4.0)  # (6, T)
    # 2. Positive spectral flux (sharp onsets: vocal syllables, sax attacks, snare hits, guitar strums)
    flux = F.pad((stem_log_mel[:, :, 1:] - stem_log_mel[:, :, :-1]).clamp_min(0.0).mean(dim=1), (1, 0))  # (6, T)
    # 3. Stem energy share (which instrument owns the topline right now?)
    total_stem_rms = stem_rms.sum(dim=0, keepdim=True).clamp_min(1e-5)
    stem_share = stem_rms / total_stem_rms  # (6, T) in [0, 1]
    # 4. Local dynamic contrast (swell/drop relative to window median RMS for that stem)
    med_rms = stem_log_rms.median(dim=-1, keepdim=True).values
    stem_contrast = stem_log_rms - med_rms  # (6, T)

    per_stem = torch.cat(
        [
            stem_log_mel,
            stem_log_rms.unsqueeze(1),
            flux.unsqueeze(1),
            stem_share.unsqueeze(1),
            stem_contrast.unsqueeze(1),
        ],
        dim=1,
    )  # (6, M + 4, T)
    per_stem_flat = rearrange(per_stem, "s c t -> t (s c)")  # (T, 252)

    # Full-mix unnormalized dynamics (4 dims): log_rms, flux, window contrast, topline-vs-rhythm ratio.
    mix_log_mel = torch.log1p(mix_mel * 50.0) / 5.0
    mix_log_rms = torch.log1p(mix_rms * 50.0) / 4.0
    mix_flux = F.pad((mix_log_mel[:, 1:] - mix_log_mel[:, :-1]).clamp_min(0.0).mean(dim=0), (1, 0))
    mix_contrast = mix_log_rms - mix_log_rms.median()
    # Topline share: (vocals + other + guitar + piano) vs (bass + drums)
    topline_rms = stem_rms[2] + stem_rms[3] + stem_rms[4] + stem_rms[5]
    topline_share = topline_rms / total_stem_rms[0]
    mix_feats = torch.stack([mix_log_rms, mix_flux, mix_contrast, topline_share], dim=-1)  # (T, 4)

    out = torch.cat([per_stem_flat, mix_feats], dim=-1)
    expected_t = max(1, (mix.numel() + hop_length - 1) // hop_length)
    return out[:min(t_frames, expected_t)].float().contiguous()


@torch.no_grad()
def separate_stereo_44k_to_16k(
    separator: BSRoformer,
    stereo_44k: torch.Tensor,
    *,
    target_sample_rate: int = 16000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate true 44.1 kHz stereo audio `(2, L_44k)` into 6 mono 16 kHz stems `(6, L_16k)` + mix `(L_16k,)`."""
    import torchaudio

    stereo = stereo_44k.detach().float()
    if stereo.ndim != 2 or stereo.shape[0] != 2:
        raise ValueError(f"Expected stereo audio shape (2, L), got {tuple(stereo.shape)}")
    sep44 = separator.separate(stereo)  # (6, 2, L_44k) on separator device
    dev = sep44.device
    sep_mono44 = sep44.mean(dim=1)
    mix44 = stereo.mean(dim=0).to(dev)
    sep16 = torchaudio.functional.resample(sep_mono44, separator.sample_rate, target_sample_rate).cpu()
    mix16 = torchaudio.functional.resample(mix44, separator.sample_rate, target_sample_rate).cpu()
    n = min(sep16.shape[-1], mix16.numel())
    return sep16[:, :n].float().contiguous(), mix16[:n].float().contiguous()


def _smooth_1d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1 or x.numel() <= 1:
        return x
    k = min(kernel_size, x.numel())
    if k % 2 == 0:
        k = max(1, k - 1)
    pad = k // 2
    padded = F.pad(x.view(1, 1, -1), (pad, pad), mode="replicate")
    return F.avg_pool1d(padded, kernel_size=k, stride=1).view(-1)


def _active_percentile_rank(x: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
    """Empirical percentile rank in [0, 1] of each frame against the song's active frames."""
    active = x[active_mask] if active_mask.any() else x
    if active.numel() < 2:
        return torch.full_like(x, 0.5)
    sorted_vals = torch.sort(active).values
    idx = torch.searchsorted(sorted_vals, x)
    return (idx.float() / float(sorted_vals.numel())).clamp(0.0, 1.0)


def extract_song_stem_features(
    stems_16k: torch.Tensor,
    mix_16k: torch.Tensor,
    *,
    sample_rate: int = 16000,
    hop_length: int = 160,
    n_fft: int = 512,
    n_mels: int = STEM_MEL_BINS,
) -> torch.Tensor:
    """Extract 100 Hz `(T, 260)` features: 256-dim stem+dynamics + 4 song-level macro-dynamics channels.

    When run on a full song, `stem_contrast` / `mix_contrast` and the 4 macro channels reflect true
    song-wide dynamics (quiet verse vs loud kiai chorus, build-ups, and drops) rather than 16s local medians.
    """
    base = extract_stem_features(
        stems_16k, mix_16k, sample_rate=sample_rate, hop_length=hop_length, n_fft=n_fft, n_mels=n_mels
    )
    t = base.shape[0]
    if t == 0:
        return torch.zeros(0, SONG_STEM_FEATURE_DIM, dtype=torch.float32, device=base.device)

    # base[:, 252] = mix_log_rms, base[:, 255] = topline_share; per-stem log_rms at s*42 + 38.
    mix_log_rms = base[:, 252]
    topline_share = base[:, 255]
    topline_log_rms = mix_log_rms * topline_share

    fps = max(1, int(round(sample_rate / hop_length)))  # 100 Hz
    smooth_mix = _smooth_1d(mix_log_rms, fps)           # ~1s loudness envelope
    smooth_top = _smooth_1d(topline_log_rms, fps)       # ~1s topline loudness envelope

    # Active mask excludes near-silent intros/outros from song-level median and percentile baselines.
    active_thresh = max(0.05, float(smooth_mix.max().item()) * 0.15)
    active_mask = smooth_mix > active_thresh
    ref_mix = smooth_mix[active_mask] if active_mask.any() else smooth_mix
    song_med = ref_mix.median()

    # 1. Song-wide relative loudness (verse < 0, chorus/kiai > 0).
    song_rel_rms = smooth_mix - song_med
    # 2. Full-song loudness percentile rank in [0, 1].
    song_rms_pct = _active_percentile_rank(smooth_mix, active_mask)
    # 3. Full-song topline loudness percentile rank in [0, 1].
    song_top_pct = _active_percentile_rank(smooth_top, active_mask)
    # 4. Multi-second energy slope (2s ahead minus 2s behind) capturing build-ups and drops.
    horizon = min(t - 1, 2 * fps)
    if horizon > 0:
        fwd = F.pad(smooth_mix[horizon:].view(1, 1, -1), (0, horizon), mode="replicate").view(-1)
        bwd = F.pad(smooth_mix[:-horizon].view(1, 1, -1), (horizon, 0), mode="replicate").view(-1)
        energy_slope = (fwd - bwd).clamp(-2.0, 2.0)
    else:
        energy_slope = torch.zeros_like(smooth_mix)

    macro = torch.stack((song_rel_rms, song_rms_pct, song_top_pct, energy_slope), dim=-1)
    return torch.cat((base, macro), dim=-1).float().contiguous()


@torch.no_grad()
def separate_16k_stems(separator: BSRoformer, wave_16k: torch.Tensor) -> torch.Tensor:
    """Separate a mono 16 kHz waveform `(L,)` into 6 mono 16 kHz stems `(6, L)`."""
    import torchaudio

    device = separator.final_norm.gamma.device
    wav16 = wave_16k.to(device=device, dtype=torch.float32).reshape(-1)
    wav44 = torchaudio.functional.resample(wav16, 16000, separator.sample_rate)
    stereo44 = torch.stack((wav44, wav44), dim=0)
    sep44 = separator.separate(stereo44)  # (6, 2, L_44k)
    sep16 = torchaudio.functional.resample(sep44.mean(dim=1), separator.sample_rate, 16000)
    target_len = wav16.numel()
    if sep16.shape[-1] > target_len:
        sep16 = sep16[:, :target_len]
    elif sep16.shape[-1] < target_len:
        sep16 = F.pad(sep16, (0, target_len - sep16.shape[-1]))
    return sep16.float().contiguous()


def frame_rms_envelope(wave_16k: torch.Tensor, n_frames: int, *, win_samples: int = 800) -> torch.Tensor:
    """Compute a smooth, unnormalized per-frame RMS envelope of shape `(n_frames,)`."""
    wav = wave_16k.detach().float().reshape(-1)
    if wav.numel() == 0 or n_frames <= 0:
        return torch.zeros(max(0, n_frames), device=wav.device, dtype=torch.float32)
    win = min(max(1, win_samples), wav.numel())
    hop = max(1, win // 4)
    padded = F.pad(wav, (win // 2, win // 2))
    frames = padded.unfold(0, win, hop)
    rms = frames.pow(2).mean(dim=-1).clamp_min(1e-12).sqrt()
    env = F.interpolate(rms.view(1, 1, -1), size=n_frames, mode="linear", align_corners=False)
    return env.view(n_frames)


def modulate_topline_states(states: torch.Tensor, topline_wave_16k: torch.Tensor) -> torch.Tensor:
    """Layer-norm MuScriptor topline states, then restore true unnormalized verse-vs-chorus loudness."""
    normed = F.layer_norm(states.float(), (states.size(-1),))
    rms = frame_rms_envelope(topline_wave_16k.to(states.device), states.size(0))
    # Quiet verse (~0.01-0.03 RMS) -> ~0.35-0.50; loud chorus / sax solo (~0.15-0.30 RMS) -> ~1.0-1.3.
    loudness_scale = 0.25 + 0.75 * (torch.log1p(rms * 50.0) / 3.0).clamp(0.0, 1.5)
    return (normed * loudness_scale.unsqueeze(-1)).contiguous()


def gate_vocal_states(
    states: torch.Tensor,
    vocal_wave_16k: torch.Tensor,
    *,
    silence_rms: float = 0.005,
    full_rms: float = 0.05,
) -> torch.Tensor:
    """Layer-norm Parakeet vocal states, then smoothly zero out instrumental / silent frames."""
    normed = F.layer_norm(states.float(), (states.size(-1),))
    rms = frame_rms_envelope(vocal_wave_16k.to(states.device), states.size(0))
    span = max(1e-5, full_rms - silence_rms)
    activity = ((rms - silence_rms) / span).clamp(0.0, 1.0)
    return (normed * activity.unsqueeze(-1)).contiguous()
