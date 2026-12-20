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

## Training from osu!lazer

Close lazer first. Point `--lazer` at the directory containing `client.realm` and
`files/`. Replace the example path if you moved your library or use Flatpak.

```sh
nix run . -- grpo --lazer "$HOME/.local/share/osu" --index-only
nix run . -- grpo --lazer "$HOME/.local/share/osu" "$HOME/v32-lazer" --tracks 10 --steps 10
```

The first command refreshes the index and prints counts without loading model
weights. The second reuses it or builds it if necessary. The reader opens a
temporary copy of the database read-only. Allow space for one database copy.
Audio and beatmap files stay in place. Keep the library unchanged during training.
The metadata cache lives under `$XDG_CACHE_HOME/mapperatorinator/lazer` (usually
`~/.cache/mapperatorinator/lazer`). A changed database creates a new index.

Only osu!standard maps with both files present and positive local star ratings
are indexed. Difficulties sharing a set and audio file form one track. Speed
augmentation is disabled because lazer provides the normal-speed rating only.
By default, `--lazer` training and RLHF filter to Ranked, Approved, Qualified,
and Loved beatmaps (`--ranked-statuses 1,2,3,4`); pass `--ranked-statuses all`
to include unranked/graveyard/local maps.
For local maps without a submission or ranking date, the import date supplies
the year. No osu! API credentials or separate MMRS export are required.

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
Training uses separate AdamW learning rates for V32 LoRA (`--lr 1e-5`), fusion
projections (`--proj-lr 1e-4`), and fusion gates (`--gate-lr 1e-3`), with
independent gradient clipping per component so scalar gates do not throttle
LoRA or projection updates.
Each group logs rewards, KL divergence, component gradient norms, clip fraction,
and gate values to stdout and `<output>/metrics.jsonl`.

To align newly initialized fusion projections with dense next-token supervision
before RL, pass `--sft-steps N` (with `--sft-accum`, `--sft-target fusion|all`,
and `--sft-optim adamw|muon`). Set `--steps 0` with `--sft-steps N` to run
supervised warm-up alone and inspect held-out NLL before launching GRPO.

### Human-in-the-loop RLHF (Blind A/B Rater + DPO)

Generate candidate A/B pairs with synced audio clips from an SFT-warmed adapter,
rate them in a local browser playfield previewer (animated hit circles, sliders,
approach circles, cursor trail, and optional hitsound ticks), and fine-tune with
Direct Preference Optimization (DPO):

```sh
nix run . -- rlhf generate --lazer "$HOME/.local/share/osu" "$HOME/rlhf-pairs" \
  --resume "$HOME/sft-both" --cache "$HOME/features" --count 60
nix run . -- rlhf rate "$HOME/rlhf-pairs" --open
nix run . -- rlhf train "$HOME/rlhf-pairs" "$HOME/v32-dpo" --cache "$HOME/features"
```

Use `--save-every N` to write periodic checkpoints (`grpo_state.pt` alongside
the adapter) and `--resume <dir>` to continue training from an existing adapter
or checkpoint (pass the same output directory to continue in-place). Existing
weight-only adapters without `grpo_state.pt` also resume cleanly.
Training stops at the group limit, the end of one dataset pass, or Ctrl+C
(saving the latest progress when at least one group updated).

### Held-out evaluation and encoder ablations

Pass `--eval-tracks N` to reserve disjoint tracks after `--tracks` and evaluate
teacher-forced NLL, KL divergence, and sampled reward breakdowns on deterministic
held-out windows (`--eval-windows`, `--eval-samples`, `--eval-every`).
When auxiliary encoders are active, evaluation reports post-hoc branch ablations
(`base`, `lora_only`, `lora+parakeet`, `lora+muscriptor`, `full`) and relative
residual RMS per encoder.

Evaluate an existing adapter without training:

```sh
nix run . -- grpo --lazer "$HOME/.local/share/osu" \
  --resume "$HOME/my-adapter" \
  --eval-only --ablate \
  --cache "$HOME/features" \
  --eval-start 100 --eval-tracks 20 --eval-windows 16
```

Run a controlled training ablation across `decoder_only`, `parakeet`,
`muscriptor`, and `both` on identical splits, seeds, and cached features:

```sh
nix run . -- grpo --lazer "$HOME/.local/share/osu" "$HOME/ablation-runs" \
  --ablate --cache "$HOME/features" \
  --tracks 100 --eval-tracks 20 --eval-windows 16 --steps 100
```

Pass `--ablate-variants decoder_only parakeet` to run a subset of variants.
The summary table is written to `<output>/ablation_summary.json`.

Run the tiny offline CPU tests from a checkout with
`nix develop -c python osuT5/test_grpo.py`. No V32 weights or dataset are needed.

### Optional audio encoders

Use `--aux parakeet`, `--aux muscriptor` or `--aux both` to add features
to the V32 encoder output. Without these flags the original GRPO path remains
available. For a controlled comparison use `--decoder-only` on the baseline
so every run freezes the V32 encoder and trains LoRA only in the decoder.

* [Parakeet CTC 0.6B](https://huggingface.co/nvidia/parakeet-ctc-0.6b)
  supplies frozen FastConformer states. This uses the CTC checkpoint supported
  by the pinned Transformers version, not Hex's TDT speech decoder.
* [MuScriptor Small](https://huggingface.co/MuScriptor/muscriptor-small)
  supplies contextual audio-prefix states from five-second chunks. Review and
  accept the gated model's noncommercial conditions on Hugging Face before
  use, then authenticate with `nix develop -c hf auth login`. The flake pins
  the Python source. Model weights are fetched separately on first use.

Each provider receives the same mono 16 kHz window as V32. Its frozen features
are normalized, interpolated to V32's time axis and projected through a
separate trainable residual branch. Both gates start at zero. The KL reference
uses the original frozen V32 encoding with the LoRA adapters disabled.

For limited GPU memory, run each encoder separately and train from the cache.
The precompute pass needs the V32 tokenizer but skips loading V32 model weights.
Substitute your MMRS path and keep the dataset, track range, seed and window
settings the same across passes. The examples use Bash.

```bash
data=/data/mmrs
cache="$HOME/.cache/mapper-features"
for encoder in parakeet muscriptor; do
  nix run . -- grpo "$data" --aux "$encoder" --cache "$cache" --precompute --steps 100
done

nix run . -- grpo "$data" "$HOME/v32-both" --steps 100 --aux both --cache "$cache" --cached-only
nix run . -- cli audio_path=/data/song.mp3 gamemode=0 difficulty=5.5 lora_path="$HOME/v32-both"
```

To try just Parakeet, precompute only that provider and train with
`--aux parakeet`. Use `--device cpu` on the precompute command to avoid GPU use.
For an on-demand run omit `--precompute` and `--cached-only`. With `--cache`,
missing entries are populated as needed. Cache keys include the exact waveform,
provider revision and feature format. Changed audio or augmentation can cause
misses. Cached-only training stops on a miss. Delete the cache to reclaim disk.

Keep `fusion.json` and `fusion.safetensors` alongside the local LoRA adapter.
Inference loads them automatically and needs the selected encoders for new
audio. Set `MAPPER_FEATURE_CACHE` to an absolute directory to cache inference
features. Weights for the frozen models are not bundled with the adapter.
Compare against V32 on held-out songs before drawing conclusions about quality.
