"""Crash-safe file writes and versioned safetensors module checkpoints."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from safetensors.torch import load_file, save_file


def atomic_write(path, write: Callable[[Path], None]) -> Path:
    """Call `write(temp_path)` in the destination folder, then atomically move it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        write(temp)
        os.replace(temp, path)
    return path


def write_json_atomic(path, payload) -> Path:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    return atomic_write(path, lambda temp: temp.write_text(text, encoding="utf-8"))


def save_module(module, directory, stem: str, manifest: dict) -> None:
    """Write `<stem>.safetensors` weights and its `<stem>.json` manifest, each atomically."""
    directory = Path(directory)
    atomic_write(directory / f"{stem}.safetensors", lambda temp: save_file(module.state_dict(), temp))
    atomic_write(directory / f"{stem}.json", lambda temp: temp.write_text(json.dumps(manifest, indent=2)))


def read_manifest(directory, stem: str, *, version=None) -> dict | None:
    """Return `<stem>.json` when it and its weights exist, checking the manifest version."""
    directory = Path(directory)
    manifest_path = directory / f"{stem}.json"
    if not manifest_path.is_file() or not (directory / f"{stem}.safetensors").is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    if version is not None and manifest.get("version") != version:
        raise ValueError(f"Unsupported {stem} version: {manifest.get('version')}")
    return manifest


def load_weights(directory, stem: str):
    return load_file(Path(directory) / f"{stem}.safetensors")
