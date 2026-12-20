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

# Checkpoints and feature layouts are part of the adapter and cache contract.
SOURCES = {
    "parakeet": ("nvidia/parakeet-ctc-0.6b", "ad09ba1cc62743fbc9814de5d2016fca9096485a", 1024),
    "muscriptor": ("MuScriptor/muscriptor-small", "8c127f603b807520fa465c838e9bfee8a91ada4e", 768),
}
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
            value = load_file(path)["features"]
        else:
            if self.require_cached:
                raise FileNotFoundError(f"Missing {name} features: {path}")
            if name not in self.providers:
                # Initializing an encoder should not alter training data augmentation.
                with torch.random.fork_rng(devices=[]):
                    self.providers[name] = {"parakeet": parakeet, "muscriptor": muscriptor}[name](device)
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


class Fusion(nn.Module):
    def __init__(self, names, width):
        super().__init__()
        self.projections = nn.ModuleDict({n: nn.Linear(SOURCES[n][2], width, bias=False) for n in names})
        self.gates = nn.ParameterDict({n: nn.Parameter(torch.zeros(())) for n in names})

    def forward(self, hidden, features):
        for name, projection in self.projections.items():
            x = features[name].to(projection.weight)
            x = F.layer_norm(x, (x.size(-1),))
            x = F.interpolate(x.transpose(1, 2), size=hidden.size(1), mode="linear", align_corners=False)
            residual = self.gates[name].tanh() * projection(x.transpose(1, 2))
            hidden = hidden + residual.to(hidden)
        return hidden

    def save(self, directory):
        names = list(self.projections)
        manifest = {"version": VERSION, "sources": {n: list(SOURCES[n]) for n in names}}
        save_file(self.state_dict(), Path(directory) / "fusion.safetensors")
        (Path(directory) / "fusion.json").write_text(json.dumps(manifest, indent=2))


def load_fusion(model, directory):
    manifest = json.loads((directory / "fusion.json").read_text())
    names = list(manifest["sources"])
    if manifest["version"] != VERSION or any(manifest["sources"][n] != list(SOURCES[n]) for n in names):
        raise ValueError("Incompatible auxiliary encoder versions")
    fusion = Fusion(names, model.config.hidden_size)
    fusion.load_state_dict(load_file(directory / "fusion.safetensors"))
    model.audio_fusion = fusion.requires_grad_(False).eval().to(model.device)
    model.audio_features = Features(names, os.getenv("MAPPER_FEATURE_CACHE"))
