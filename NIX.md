# Mapperatorinator on NixOS

This flake packages [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)
for x86_64 Linux with Python 3.11, PyTorch 2.10 with CUDA 12.8 and Qt 5.

```sh
nix run .                       # Web UI
nix run . -- --browser          # Serve locally without an embedded window
nix run . -- cli --help         # Inference options
nix run . -- mai-mod --help     # MaiMod options
nix develop                     # Same Python environment plus uv
```

In browser mode, open the printed loopback URL. Browse opens a file dialog
on the machine running Mapperatorinator. Press Ctrl+C to stop the server.

Run `nix run . -- cuda-check` to identify the GPU and test a CUDA matrix
multiplication. The host must provide a compatible NVIDIA driver. The flake
includes the CUDA runtime. Mapperatorinator selects CUDA automatically when
available and otherwise uses the CPU. Pass `device=cuda` or `device=cpu` to
the CLI to select a device explicitly.

Use absolute paths for input and output. The launcher runs from a writable
copy of this checkout under `$XDG_CACHE_HOME/mapperatorinator` (by default
`~/.cache/mapperatorinator`) because upstream uses relative paths.

Nix builds the Python environment from `uv.lock`. Model weights are separate.
The first generation downloads the selected model from Hugging Face.
To prefetch the default model, run this inside `nix develop`:

```sh
hf download OliBomby/Mapperatorinator-v32
```

To update Python dependencies, edit `pyproject.toml`, run `uv lock` in the
development shell and rebuild with `nix build`. When updating
`requirements.txt`, compare it with the project dependencies.
Slider is pinned to the upstream author's fork. QtPy and PyQtWebEngine select
the Qt 5 backend for pywebview.

## Experimental GRPO fine-tuning

Use a training machine with a compatible NVIDIA GPU and a local MMRS dataset
containing `metadata.parquet` and the corresponding beatmap sets. This command
loads the V32 osu!standard checkpoint from Hugging Face and writes a new LoRA
adapter. It does not overwrite the base weights or an existing output directory.

```sh
nix run . -- grpo /data/mmrs "$HOME/v32-grpo" --steps 10 --group 4 --tokens 96
nix run . -- cli audio_path=/data/song.mp3 gamemode=0 difficulty=5.5 lora_path="$HOME/v32-grpo"
```

Without Nix, run `python osuT5/train_grpo.py` with the same trainer arguments.
Use `--help` for all options. Start with `--group 2` if memory is tight.
The trainer uses one device, FP32 weights and SDPA. It reuses audio encodings
during sampling and rescores one continuation at a time with gradients.

Each group shares the audio, conditioning and timing prefix of a training
example. The policy samples short MAP continuations. The reward compares circle
and slider-head onsets (45%), hit count (20%), mean movement speed (20%) and
adjacent object-type/rhythm patterns (15%) with the reference segment. Malformed
hits, non-increasing times and out-of-bounds positions incur penalties.
These are proxies for playability and difficulty. The trainer does not calculate
star ratings, check all ranking criteria, or evaluate complete slider geometry.
Use `--rate` to give each printed hit list a 0–5 rating, weighted equally with
the automatic reward. This is a text review, not an audio or gameplay preview.

GRPO normalizes rewards within each group, clips probability ratios at 0.8–1.2
and penalizes KL divergence from the frozen base. Each group gets two optimizer
steps by default. Ties count toward the group limit but skip optimization.
Training stops at the group limit or the end of one dataset pass. The adapter
is saved only at the end and only if at least one group had differing rewards.
Evaluate it on held-out songs before relying on it.

Run the tiny offline CPU tests from a checkout with
`nix develop -c python osuT5/test_grpo.py`. No V32 weights or dataset are needed.
