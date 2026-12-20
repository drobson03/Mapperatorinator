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

In browser mode, open the printed loopback URL and enter file paths manually.
Native file dialogs require the embedded window. Press Ctrl+C to stop the server.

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
