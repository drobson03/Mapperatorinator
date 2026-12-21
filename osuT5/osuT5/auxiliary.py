"""Frozen 16 kHz audio feature providers and trainable V32 residual fusion."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from .bs_roformer import (
    BS_ROFORMER_REPO,
    BS_ROFORMER_REVISION,
    STEM_FEATURE_DIM,
    extract_stem_features,
    load_bs_roformer_sw,
)

# Checkpoints and feature layouts are part of the adapter and cache contract.
SOURCES = {
    "parakeet": ("nvidia/parakeet-ctc-0.6b", "ad09ba1cc62743fbc9814de5d2016fca9096485a", 1024),
    "muscriptor": ("MuScriptor/muscriptor-small", "8c127f603b807520fa465c838e9bfee8a91ada4e", 768),
    "stems": (BS_ROFORMER_REPO, BS_ROFORMER_REVISION, STEM_FEATURE_DIM),
}
# Encoders whose features already live on a fixed, unnormalized energy scale.
UNNORMALIZED_SOURCES = frozenset({"stems"})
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


def music_states(transcriber, wave):
    """Use contextual audio-prefix states before MuScriptor discards the prefix."""
    model = transcriber._model
    provider = model.condition_provider
    chunks = []
    for chunk in wave.split(80000):
        padded = F.pad(chunk, (0, 80000 - len(chunk)))
        conditions = transcriber._build_conditions(padded[None])
        tensors = provider(provider.tokenize(conditions))
        # LMModel.forward prepends each conditioner in turn, audio last.
        prefix = torch.cat([x for x, _ in reversed(list(tensors.values()))], dim=1)
        states = model.transformer(prefix, prepend_length=prefix.size(1))
        if model.out_norm is not None:
            states = model.out_norm(states)
        chunks.append(states[0, :(len(chunk) + 159) // 160])
    return torch.cat(chunks)


def muscriptor(device):
    from huggingface_hub import snapshot_download
    from muscriptor import TranscriptionModel
    repo, revision, _ = SOURCES["muscriptor"]
    folder = snapshot_download(repo, revision=revision, allow_patterns=["config.json", "model.safetensors"])
    model = TranscriptionModel.load_model(Path(folder) / "model.safetensors", device=device)
    model._model.requires_grad_(False).eval()
    return lambda wave: music_states(model, wave.to(device))


def stems(device):
    """6-stem BS-RoFormer-SW (bass/drums/other/vocals/guitar/piano) + unnormalized dynamics."""
    import torchaudio

    repo, revision, _ = SOURCES["stems"]
    separator = load_bs_roformer_sw(device, repo=repo, revision=revision)
    target_sr = separator.sample_rate

    def extract(wave):
        wav16 = wave.to(device=device, dtype=torch.float32)
        wav44 = torchaudio.functional.resample(wav16, 16000, target_sr)
        stereo44 = torch.stack((wav44, wav44), dim=0)
        sep44 = separator.separate(stereo44)  # (6, 2, L_44k)
        sep16 = torchaudio.functional.resample(sep44.mean(dim=1), target_sr, 16000)
        return extract_stem_features(sep16, wav16)

    return extract


class Features:
    """Load frozen models lazily. A warm cache needs no auxiliary model memory."""
    def __init__(self, names, directory=None, *, require_cached=False):
        self.names = tuple(names)
        self.directory = Path(directory) if directory else None
        self.require_cached = require_cached
        self.providers = {}

    @torch.no_grad()
    def one(self, name, wave, device):
        path = None
        if self.directory:
            digest = hashlib.sha256(wave.numpy().tobytes()).hexdigest()
            path = self.directory / f"v{VERSION}-{name}-{SOURCES[name][1]}" / f"{digest}.safetensors"
        if path and path.is_file():
            value = load_file(path)["features"].float()
        else:
            if self.require_cached:
                raise FileNotFoundError(f"Missing {name} features: {path}")
            if name not in self.providers:
                # Initializing an encoder should not alter training data augmentation.
                with torch.random.fork_rng(devices=[]):
                    providers = {"parakeet": parakeet, "muscriptor": muscriptor, "stems": stems}
                    self.providers[name] = providers[name](device)
            with torch.autocast(device_type=device.type, enabled=False):
                value = self.providers[name](wave).float().cpu().contiguous()
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as tmp:
                    temp = Path(tmp) / "features"
                    save_file({"features": value}, temp)
                    os.replace(temp, path)
        if value.ndim != 2 or not len(value) or value.size(1) != SOURCES[name][2] or not value.isfinite().all():
            raise ValueError(f"Invalid {name} features")
        return value

    def __call__(self, frames):
        waves = frames.detach().cpu().float().contiguous()
        return {name: torch.stack([self.one(name, wave, frames.device) for wave in waves]).to(frames.device)
                for name in self.names}


def _make_projection(in_dim, width, proj_type="linear"):
    if proj_type == "linear":
        return nn.Linear(in_dim, width, bias=False)
    if proj_type == "mlp":
        return nn.Sequential(
            nn.Linear(in_dim, width, bias=False),
            nn.GELU(),
            nn.Linear(width, width, bias=False),
        )
    raise ValueError(f"Unsupported fusion projection type: {proj_type}")


class Fusion(nn.Module):
    def __init__(self, names, width, proj_type="linear"):
        super().__init__()
        self.width = int(width)
        self.proj_type = proj_type
        self.projections = nn.ModuleDict({n: _make_projection(SOURCES[n][2], self.width, proj_type) for n in names})
        self.gates = nn.ParameterDict({n: nn.Parameter(torch.zeros(())) for n in names})

    def add_source(self, name):
        """Attach a new zero-init auxiliary encoder branch alongside existing trained branches."""
        if name not in SOURCES:
            raise ValueError(f"Unknown auxiliary encoder: {name}")
        if name in self.projections:
            return
        ref = next(self.parameters(), None)
        device = ref.device if ref is not None else None
        dtype = ref.dtype if ref is not None else None
        proj = _make_projection(SOURCES[name][2], self.width, self.proj_type)
        gate = nn.Parameter(torch.zeros(()))
        if device is not None:
            proj = proj.to(device=device, dtype=dtype)
            gate = nn.Parameter(gate.to(device=device, dtype=dtype))
        self.projections[name] = proj
        self.gates[name] = gate

    def _residual(self, name, hidden, features):
        projection = self.projections[name]
        ref_param = next(projection.parameters())
        x = features[name].to(ref_param)
        if name not in UNNORMALIZED_SOURCES:
            x = F.layer_norm(x, (x.size(-1),))
        x = F.interpolate(x.transpose(1, 2), size=hidden.size(1), mode="linear", align_corners=False)
        return self.gates[name].tanh() * projection(x.transpose(1, 2))

    def forward(self, hidden, features, active=None):
        names = list(self.projections) if active is None else list(active)
        for name in names:
            if name not in self.projections:
                raise KeyError(f"Unknown auxiliary encoder for fusion: {name}")
            residual = self._residual(name, hidden, features)
            hidden = hidden + residual.to(hidden)
        return hidden

    @torch.no_grad()
    def stats(self, hidden=None, features=None, active=None):
        names = list(self.projections) if active is None else list(active)
        hidden_rms = hidden.detach().float().pow(2).mean().sqrt().clamp_min(1e-8).item() if hidden is not None else None
        result = {}
        for name in names:
            if name not in self.projections:
                raise KeyError(f"Unknown auxiliary encoder for fusion: {name}")
            proj_norm = sum(
                p.detach().float().pow(2).sum().item() for p in self.projections[name].parameters()
            ) ** 0.5
            entry = {
                "gate": self.gates[name].detach().tanh().item(),
                "proj_norm": proj_norm,
            }
            if hidden is not None and features is not None and name in features:
                residual_rms = self._residual(name, hidden, features).detach().float().pow(2).mean().sqrt().item()
                entry["residual_rms"] = residual_rms
                entry["relative_rms"] = residual_rms / hidden_rms
            result[name] = entry
        return result

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        names = list(self.projections)
        manifest = {
            "version": VERSION,
            "proj_type": self.proj_type,
            "sources": {n: list(SOURCES[n]) for n in names},
        }
        with TemporaryDirectory(dir=directory) as tmp:
            weights_tmp = Path(tmp) / "fusion.safetensors"
            manifest_tmp = Path(tmp) / "fusion.json"
            save_file(self.state_dict(), weights_tmp)
            manifest_tmp.write_text(json.dumps(manifest, indent=2))
            os.replace(weights_tmp, directory / "fusion.safetensors")
            os.replace(manifest_tmp, directory / "fusion.json")


def read_fusion_sources(directory):
    manifest_path = Path(directory) / "fusion.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    names = list(manifest["sources"])
    if manifest["version"] != VERSION or any(manifest["sources"][n] != list(SOURCES[n]) for n in names):
        raise ValueError("Incompatible auxiliary encoder versions")
    return names


def load_fusion(model, directory, *, trainable=False):
    directory = Path(directory)
    names = read_fusion_sources(directory)
    if names is None:
        raise FileNotFoundError(f"Missing fusion.json in {directory}")
    manifest = json.loads((directory / "fusion.json").read_text())
    proj_type = manifest.get("proj_type", "linear")
    fusion = Fusion(names, model.config.hidden_size, proj_type=proj_type)
    fusion.load_state_dict(load_file(directory / "fusion.safetensors"))
    if trainable:
        model.audio_fusion = fusion.requires_grad_(True).to(model.device)
    else:
        model.audio_fusion = fusion.requires_grad_(False).eval().to(model.device)
        model.audio_features = Features(names, os.getenv("MAPPER_FEATURE_CACHE"))
