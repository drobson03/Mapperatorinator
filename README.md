# Mappu

**Mappu** generates full-song **osu!standard** beatmaps straight from audio.

> ### Use this tool responsibly. Always disclose the use of AI in your beatmaps.

Originally forked from [OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator), Mappu is now powered by **Mappu** — a 125M-parameter autoregressive full-song audio-to-beatmap model trained on 204 shards of osu!standard beatmaps rated with exact osu!lazer `rosu-pp` (star rating, aim, speed) plus 79 osu!std community style tags and mapper conditioning.

- **Weights on Hugging Face (`safetensors`, ungated):** [`drobson03/mappu`](https://huggingface.co/drobson03/mappu) — downloaded automatically on first run with zero pickle loading and zero gated logins.
- **Built-in audio timing:** Detects BPM, phase offset, downbeats, and tempo changes directly from raw audio (or accepts `--bpm`/`--offset`, or exact human redlines via `--ref-osu`).
- **Exact Blood `rosu-pp` Best-of-K selection:** Generates multiple full-song candidates and picks the closest star rating and cleanest playfield geometry, exporting a ready-to-play zero-delay `.osz` with automatic break periods and audio tag metadata.
- **Legacy V32 support preserved:** Upstream V32 checkpoints (`OliBomby/Mapperatorinator-v32`) remain available under `mappu v32`.

## Quick Start

Requires Python `3.11` or `3.12` and `ffmpeg` on `PATH`. Works on **Windows (NVIDIA CUDA / CPU)**, **macOS (Apple Silicon MPS / CPU)**, and **Linux (CUDA / CPU / NixOS)**.

### Windows, macOS, and Linux (`uv` or `pip`)

```sh
# Install directly from GitHub with uv (recommended — pulls CUDA 12.8 on Windows/Linux, MPS on macOS, and rosu-pp-py automatically)
git clone https://github.com/drobson03/mappu.git
cd mappu
uv sync
uv run mappu generate path/to/song.mp3 --sr 5.5

# Or install with plain pip (make sure PyTorch matches your GPU if using NVIDIA CUDA)
pip install git+https://github.com/drobson03/mappu.git
mappu generate path/to/song.mp3 --sr 5.5 --default-style-tags --cfg 1.5
```

- **Core Physics, Star Rating & PP:** Linux `x86_64` uses the bundled Blood core library (`mappu/core/libmappu_core.so`, also compiled to `web/public/mappu_core.wasm` for the browser); Windows, macOS, and ARM64 automatically install the matching [`drobson03/rosu-pp-py@lazer-20260706`](https://github.com/drobson03/rosu-pp-py/tree/lazer-20260706) fork (requires Rust/Cargo to build from source if no prebuilt wheel is installed).
- **Check your setup:** Run `mappu cuda-check` to inspect PyTorch, selected device (`cuda` / `mps` / `cpu`), active `rosu-pp` backend, and `ffmpeg`.

### NixOS / Nix Flake (x86_64 Linux + CUDA 12.8)

See [NIX.md](NIX.md) for Nix details.

```sh
# Generate a 5.5★ beatmap directly from any audio file (auto-downloads drobson03/mappu)
nix run . -- generate /path/to/song.mp3 --sr 5.5

# Steer style with osu! community tags and classifier-free guidance
nix run . -- generate /path/to/song.mp3 --sr 5.8 \
  --default-style-tags --cfg 1.5 --out /path/to/output.osz

# Development shell (same environment + uv)
nix develop
mappu generate /path/to/song.mp3 --sr 5.5
```

## Generation Options (`mappu generate`)

```sh
mappu generate AUDIO [options]
```

| Flag | Default | Description |
| --- | --- | --- |
| `AUDIO` / `--audio` | required | Input audio file (`.mp3`, `.ogg`, `.flac`, `.wav`) |
| `-o`, `--out` | `<stem> (Mappu <sr>).osz` | Output `.osz` path (also writes companion `.osu`) |
| `--sr` | `5.5` | Target osu!lazer star rating (`AR`/`OD`/`HP`/`SM` auto-scale if omitted) |
| `--cs`, `--ar`, `--od`, `--hp`, `--sm` | auto | Override individual beatmap difficulty settings |
| `--pos-tags` | none | Comma-separated osu!std style tags (e.g. `"style/clean,streams/flow aim"`) |
| `--neg-tags` | none | Negative style tags for CFG contrast (e.g. `"style/messy,reading/overlaps"`) |
| `--default-style-tags` | off | Apply clean/flow positive tags vs messy/chaotic/overlaps negative tags |
| `--list-tags` | — | Print all 79 canonical osu!std community tags and exit |
| `--mapper-user-id` | `0` | Raw osu! mapper `UserId` for style conditioning |
| `--cfg` | `1.25` | Classifier-free guidance scale (try `1.4–1.6` with tags/mapper ID) |
| `--ref-osu` | none | Reference `.osu`/`.osz` to reuse exact human redlines & metadata |
| `--bpm` / `--offset` / `--meter` | auto | Manual BPM/offset override (if `--offset` is omitted, auto-locked to audio) |
| `--bg` | none | Optional background image embedded into the `.osz` |
| `--candidates` | `6` | Number of full-song candidates scored with Blood `rosu-pp` |
| `--ckpt` | `drobson03/mappu` | Hugging Face repo ID or local `.safetensors` / `.pt` checkpoint |
| `--aux` | `none` | Optional auxiliary encoders (`none`, `stems`, `full`, `auto`); `none` is fastest and requires no gated HF login |

### Examples

```sh
# List all 79 valid osu!std style tags
mappu generate --list-tags

# Custom tags + specific mapper style + known BPM
mappu generate song.mp3 --sr 6.0 --bpm 180 \
  --pos-tags "style/clean,streams/flow aim,skillset/jumps" \
  --neg-tags "style/messy,expression/chaotic,reading/overlaps" \
  --mapper-user-id 123456 --cfg 1.5

# Reuse exact timing from an existing timed .osu or .osz
mappu generate song.mp3 --ref-osu timed.osu --sr 5.5 --out song.osz
```

## All Commands

| Command | Purpose |
| --- | --- |
| `generate` | Generate an osu!standard beatmap from audio with **Mappu** |
| `v32` | Legacy V32 Whisper-style generator (Hydra overrides) |
| `train` | Supervised V32 training (`-cn v32`, `-cn v32-mini`, `-cn lora_v32`, ...) |
| `test` | Evaluate a V32 checkpoint on a held-out split |
| `rl` | V32 LoRA fine-tuning: `index`, `features`, `train` (SFT/GRPO), `ablate`, `eval`, `pairs`, `rate`, `dpo` |
| `push` | Upload a trained V32 checkpoint to Hugging Face |
| `cuda-check` | Print the GPU and test a CUDA matrix multiplication |

## How Mappu Works

1. **Stage 0 — Audio Timing:** Extracts a 2 ms-hop percussive onset envelope, discovers candidate tempos across musical octaves, phase-locks beats and 4/4 downbeats, and detects steady vs variable-BPM passages (or reuses exact `--ref-osu` redlines).
2. **2-Scale Stereo Audio Encoder:** Encodes 128-dim stereo HPSS spectrograms + 13-dim beat-grid features across 12 slots/beat using a fine sliding-window Conformer + a coarse full-song beat Transformer for macro song structure (verses, choruses, kiai builds).
3. **Causal Autoregressive + Micro-Token Decoder:** Generates each hit object sequentially with KV caching, predicting rhythm gap (`delta`), object type/new-combo, cursor-relative polar distance & turn angle, slider span/velocity/repeats, and cubic Bezier curve controls — with hard playfield boundary and slider-velocity redline-reset invariants.
4. **Best-of-K Blood `rosu-pp` Selection:** Scores candidates against the target star rating and playability geometry, adds osu!lazer break periods, and packages a zero-delay OGG `.osz`.

## Training & Legacy V32

- **Mappu pretraining & fine-tuning:** See `mappu/engine/web_pretrain.py` (streaming `project-riz/osu-beatmaps` with exact Blood `rosu-pp`) and `mappu/engine/train.py` (local osu!lazer RQL fine-tuning with `--freeze-backbone` and differential adapter LRs). Export checkpoints to safe `model.safetensors` with `mappu generate --ckpt best_weights.pt --export-safetensors out_dir/`.
- **Legacy V32 / LoRA / RL:** Run `mappu v32 audio_path=/data/song.mp3 output_path=/data/out difficulty=5.5` or see [NIX.md](NIX.md) for osu!lazer indexing, GRPO, and DPO workflows.

## Tests

```sh
nix develop -c python -m unittest discover -s tests
nix flake check
```

The offline CPU test suite requires neither Hugging Face downloads nor a dataset.

## Credits

Mappu started from [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) by [OliBomby](https://github.com/OliBomby). Upstream thanks:

1. The authors of [osuT5](https://github.com/gyataro/osuT5) for their training code.
2. Hugging Face team for their [tools](https://huggingface.co/docs/transformers/index).
3. [Jason Won](https://github.com/jaswon) and [Richard Nagyfi](https://github.com/sedthh) for bouncing ideas.
4. [Marvin](https://github.com/minetoblend) for donating training credits.
5. The osu! community for the beatmaps.
