# Mapperatorinator on NixOS

This flake packages this osu!standard, V32-only fork of
[Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)
for x86_64 Linux with Python 3.11 and PyTorch 2.10 with CUDA 12.8.

```sh
nix run . -- --help             # All commands
nix run . -- generate --help    # Inference options
nix run . -- rl --help          # LoRA fine-tuning (SFT, GRPO, DPO)
nix develop                     # Same Python environment plus uv
```

Inside `nix develop`, `mapperatorinator <command>` runs the checkout itself
(the shell puts it on `PYTHONPATH`), so edits take effect without a rebuild.
Without Nix, run `python -m mapperatorinator <command>` from the repository root.

Run `nix run . -- cuda-check` to identify the GPU and test a CUDA matrix
multiplication. The host must provide a compatible NVIDIA driver. The flake
includes the CUDA runtime. Mapperatorinator selects CUDA automatically when
available and otherwise uses the CPU. Pass `device=cuda` or `device=cpu` to
`generate` to select a device explicitly.

Use absolute paths for input and output. Configs and bundled data ship inside
the package; logs and Hydra run directories go to `$MAPPERATORINATOR_STATE_DIR`,
else `$XDG_STATE_HOME/mapperatorinator` (by default
`~/.local/state/mapperatorinator`).

Nix builds the Python environment from `uv.lock`. Model weights are separate.
The first generation downloads the selected model from Hugging Face.
To prefetch the default model, run this inside `nix develop`:

```sh
hf download OliBomby/Mapperatorinator-v32
```

To update Python dependencies, edit `pyproject.toml`, run `uv lock` in the
development shell and rebuild with `nix build`.
Slider is pinned to the upstream author's fork.

Star ratings and PP come from `rosu-pp/rosu-pp-blood`, a port of the osu!standard
part of rosu-pp to [Blood](https://blood-lang.org/). It rates a perfect play with
no mods or HD, at any clock rate. The flake builds it with a pinned Blood 0.0.19
and passes the library to Python in `ROSU_BLOOD_LIB`. To try a change to it,
build it inside `nix develop` and point the variable at your copy:

```sh
(cd rosu-pp/rosu-pp-blood && blood test && blood build . --emit cdylib -o librosu_blood.so)
export ROSU_BLOOD_LIB="$PWD/rosu-pp/rosu-pp-blood/librosu_blood.so"
python -m unittest discover -s tests -p "test_rosu*.py"
```

The Rust original is in the `lazer-20260706` branches of
[rosu-pp](https://github.com/drobson03/rosu-pp/tree/lazer-20260706) and
[rosu-pp-py](https://github.com/drobson03/rosu-pp-py/tree/lazer-20260706).
`tests/test_rosu_parity.py` compares the port with numbers recorded from it, and
says how to record them again.

## Training from osu!lazer

Close lazer first. Point `--lazer` at the directory containing `client.realm` and
`files/`. Replace the example path if you moved your library or use Flatpak.

```sh
nix run . -- rl index "$HOME/.local/share/osu"
nix run . -- rl train --lazer "$HOME/.local/share/osu" "$HOME/v32-lazer" --tracks 10 --steps 10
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
nix run . -- rl train /data/mmrs "$HOME/v32-grpo" --steps 10 --group 4 --tokens 96
nix run . -- generate audio_path=/data/song.mp3 difficulty=5.5 lora_path="$HOME/v32-grpo"
```

`rl` has one subcommand per job: `index`, `features`, `train`, `ablate`,
`eval`, `pairs`, `rate` and `dpo`. Use `rl <subcommand> --help` for all options. Start with `--group 2` if memory is tight.
The trainer uses one device, FP32 weights and SDPA. It reuses audio encodings
during sampling and rescores one continuation at a time with gradients.

Each group shares the audio, conditioning and timing prefix of a training
example. The policy samples short MAP continuations using inference-matched
sampling (`--temperature 0.9`, `--top-p 0.9`) with monotonic `TIME_SHIFT`
masking, and decodes full circle and slider geometry (paths, repeats, durations,
and slider tails). Token-truncated rollouts are compared against the reference
over their shared musical time span so multi-token sliders are not penalized for
covering less audio time within a fixed token budget.

The reward combines onset timing (25%), density (12%), tail-to-head movement
flow & spacing (12%), pattern variety (8%), rhythm & radius-aware general
stacking/overlap across consecutive and recent hits (13%), exact 2026 Q2
osu!lazer `rosu-pp` star rating calibration (18%), and SS PP / skill balance /
strain-spike guarding (12%), minus penalties for malformed tokens, non-increasing
times, or out-of-bounds coordinates. Use `--rate` to blend manual 0–5 ratings
equally with the automatic reward.

GRPO normalizes rewards within each group (skipping near-tie groups with
`std < 0.02` and flooring the denominator at `0.05` so noise is not amplified),
clips probability ratios at 0.8–1.2, and penalizes exact per-state KL divergence
against either the SFT starting policy (`--kl-anchor sft`, persisted in
`ref_anchor.pt` across resumes) or stock V32 (`--kl-anchor base`). Held-out
evaluation deterministically mixes cold-start and 50%-lookback mid-song
continuation windows and auto-saves `best_sft/` (lowest NLL) and `best_grpo/`
(strictly improving over the pre-GRPO baseline). Each group gets two optimizer
steps by default.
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
nix run . -- rl pairs --lazer "$HOME/.local/share/osu" "$HOME/rlhf-pairs" \
  --resume "$HOME/sft-both" --cache "$HOME/features" --count 60
nix run . -- rl rate "$HOME/rlhf-pairs" --open
nix run . -- rl dpo "$HOME/rlhf-pairs" "$HOME/v32-dpo" --cache "$HOME/features"
```

For `rl train`, use `--save-every N` to write periodic checkpoints (`grpo_state.pt` alongside
the adapter) and `--resume <dir>` to continue training from an existing adapter
or checkpoint (pass the same output directory to continue in-place). Existing
weight-only adapters without `grpo_state.pt` also resume cleanly.
Training stops at the group limit, the end of one dataset pass, or Ctrl+C
(saving the latest progress when at least one group updated).

### Held-out evaluation and encoder ablations

Pass `--eval-tracks N` to `rl train` to reserve disjoint tracks after `--tracks` and evaluate
teacher-forced NLL, KL divergence, and sampled reward breakdowns on deterministic
held-out windows (`--eval-windows`, `--eval-samples`, `--eval-every`).
When auxiliary encoders are active, evaluation reports post-hoc branch ablations
(`base`, `lora_only`, `lora+parakeet`, `lora+muscriptor`, `full`) and relative
residual RMS per encoder.

Evaluate an existing adapter without training:

```sh
nix run . -- rl eval --lazer "$HOME/.local/share/osu" \
  --resume "$HOME/my-adapter" \
  --ablate-gates \
  --cache "$HOME/features" \
  --eval-start 100 --eval-tracks 20 --eval-windows 16
```

Run a controlled training ablation across `decoder_only`, `parakeet`,
`muscriptor`, and `both` on identical splits, seeds, and cached features:

```sh
nix run . -- rl ablate --lazer "$HOME/.local/share/osu" "$HOME/ablation-runs" \
  --cache "$HOME/features" \
  --tracks 100 --eval-tracks 20 --eval-windows 16 --steps 100
```

Pass `--variants decoder_only parakeet` to run a subset of variants.
The summary table is written to `<output>/ablation_summary.json`.

Run the tiny offline CPU tests from a checkout with
`nix develop -c python -m unittest discover -s tests`. No V32 weights or dataset are needed.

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
`rl features` needs the V32 tokenizer but skips loading V32 model weights.
Substitute your MMRS path and keep the dataset, track range, seed and window
settings the same across passes. The examples use Bash.

```bash
data=/data/mmrs
cache="$HOME/.cache/mapper-features"
for encoder in parakeet muscriptor; do
  nix run . -- rl features "$data" --aux "$encoder" --cache "$cache" --windows 100
done

nix run . -- rl train "$data" "$HOME/v32-both" --steps 100 --aux both --cache "$cache" --cached-only
nix run . -- generate audio_path=/data/song.mp3 difficulty=5.5 lora_path="$HOME/v32-both"
```

To try just Parakeet, cache only that provider and train with
`--aux parakeet`. Use `--device cpu` on `rl features` to avoid GPU use.
For an on-demand run skip `rl features` and `--cached-only`. With `--cache`,
missing entries are populated as needed. Cache keys include the exact waveform,
provider revision and feature format. Changed audio or augmentation can cause
misses. Cached-only training stops on a miss. Delete the cache to reclaim disk.

Keep `fusion.json` and `fusion.safetensors` alongside the local LoRA adapter.
Inference loads them automatically and needs the selected encoders for new
audio. Set `MAPPER_FEATURE_CACHE` to an absolute directory to cache inference
features. Weights for the frozen models are not bundled with the adapter.
Compare against V32 on held-out songs before drawing conclusions about quality.
