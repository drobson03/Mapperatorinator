# Mapperatorinator

Mapperatorinator generates osu!standard beatmaps from audio. It uses a
Whisper-style encoder-decoder that reads log-mel spectrogram frames and writes
a sequence of beatmap event tokens.

This fork is a standalone, cut-down version of
[OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator):

- **One model family:** V32 and V32-mini. Upstream V32 checkpoints on Hugging
  Face (`OliBomby/Mapperatorinator-v32`) load unchanged, and the token
  vocabulary layout is identical to V32's.
- **osu!standard only.** Taiko, catch and mania support has been removed.
- **Command line only.** Inference, supervised training and evaluation, LoRA
  fine-tuning with SFT/GRPO/DPO, and Hugging Face upload. The desktop/web UI,
  diffusion refiner, mapper classifier, MaiMod, FID/eval scripts, Docker files
  and Colab notebooks have been removed.

### Use this tool responsibly. Always disclose the use of AI in your beatmaps.

## Installation

The supported setup is the Nix flake (x86_64 Linux, Python 3.11, PyTorch 2.10
with CUDA 12.8). See [NIX.md](NIX.md) for details.

```sh
nix run . -- --help             # All commands
nix run . -- generate audio_path=/data/song.mp3 output_path=/data/out difficulty=5
nix develop                     # Development shell with the same environment plus uv
```

Without Nix, install the locked environment with [uv](https://docs.astral.sh/uv/)
and run commands from the repository root:

```sh
uv sync
uv run python -m mapperatorinator --help
```

Star ratings and PP also need the library in `rosu-pp/rosu-pp-blood`, which uv
does not build. Without it they are left out, with a warning. To build it,
install [Blood](https://blood-lang.org/) 0.0.19, Clang and lld, then run:

```sh
(cd rosu-pp/rosu-pp-blood && blood build . --emit cdylib -o librosu_blood.so)
export ROSU_BLOOD_LIB="$PWD/rosu-pp/rosu-pp-blood/librosu_blood.so"
```

Model weights are not bundled. The first generation downloads the selected
model from Hugging Face.

## Commands

| Command | Purpose |
| --- | --- |
| `generate` | Generate a beatmap from audio (Hydra overrides) |
| `train` | Supervised training (`-cn v32`, `-cn v32-mini`, `-cn lora_v32`, ...) |
| `test` | Evaluate a checkpoint on a held-out split |
| `rl` | LoRA fine-tuning: `index`, `features`, `train` (SFT/GRPO), `ablate`, `eval`, `pairs`, `rate`, `dpo` |
| `push` | Upload a trained checkpoint to Hugging Face |
| `cuda-check` | Print the GPU and test a CUDA matrix multiplication |

## Inference

`generate` takes [Hydra override syntax](https://hydra.cc/docs/advanced/override_grammar/basic/).
See `mapperatorinator/configs/inference/default.yaml` for every parameter;
`v32.yaml` (the default) and `v32-mini.yaml` select the model.

```
mapperatorinator generate \
  audio_path           [Path to input audio] \
  output_path          [Path to output directory] \
  beatmap_path         [.osu file used to autofill metadata and output_path, or as a reference] \

  difficulty           [Star rating to generate] \
  mapper_id            [Mapper user ID for style] \
  year                 [Upload year to simulate (2007-2024)] \
  hitsounded           [Whether to add hitsounds] \
  slider_multiplier    [Slider velocity multiplier] \
  circle_size          [Circle size] \
  descriptors          [List of beatmap user tags for style] \
  negative_descriptors [List of user tags to steer away from with classifier-free guidance] \

  add_to_beatmap       [Add the generated content to the reference beatmap] \
  start_time           [Generation start time in milliseconds] \
  end_time             [Generation end time in milliseconds] \
  in_context           [Extra context from the reference beatmap: [NONE] or [TIMING]] \
  output_type          [Content to generate: [MAP] or [TIMING]] \
  cfg_scale            [Classifier-free guidance scale] \
  super_timing         [Use the slow, accurate variable-BPM timing generator] \
  lora_path            [Local path or Hugging Face repo of a LoRA adapter] \
  seed                 [Random seed] \
```

Example:

```sh
mapperatorinator generate audio_path=/data/song.mp3 output_path=/data/out \
  difficulty=5.5 year=2023 descriptors="['skillset/jumps','style/clean']"
```

### Generation tips

- Always pass `difficulty` and a `year` between 2007 and 2024; otherwise the
  style and difficulty can drift.
- Increase `cfg_scale` to strengthen `mapper_id` and `descriptors`.
  `negative_descriptors` only has an effect when `cfg_scale > 1`; give as many
  negative descriptors as descriptors.
- If the song already has timing, pass `beatmap_path=... in_context=[TIMING]`.
  This is faster and more accurate.
- To remap part of a beatmap, use `beatmap_path`, `start_time`, `end_time` and
  `add_to_beatmap=true`.
- To generate timing only, use `super_timing=true output_type=[TIMING]`.
- Descriptors are [osu! beatmap tags](https://osu.ppy.sh/wiki/en/Beatmap/Beatmap_tags).

## How it works

### Tokenization

Beatmaps are converted to an event sequence that maps one-to-one onto tokens:
hit objects, slider anchors and per-slider velocity, new combos, hitsounds,
volumes and timing. Times are quantized to 10 ms. Positions are quantized to a
32-pixel grid, and an optional refinement token gives 2-pixel precision.

![Tokenization](https://github.com/user-attachments/assets/84efde76-4c27-48a1-b8ce-beceddd9e695)

### Model

The backbone (`VarWhisper`) is a modified
[Whisper](https://huggingface.co/docs/transformers/en/model_doc/whisper) with
RoPE and optional sliding-window layers. Training uses PyTorch FlexAttention,
which skips padded and causally masked blocks; generation uses SDPA with a KV
cache. The encoder reads 128-bin log-mel frames, one per position. The decoder predicts a
softmax over the event vocabulary. Output is sparse: tokens are only emitted
where something happens.

Conditioning tokens come before the SOS token: difficulty, mapper, year, song
length, circle size, global slider velocity, descriptors and so on. They have
no labels during training and are randomly replaced by "unknown" tokens, so
any of them can be left unset at inference.

### Long songs

The model sees 16.4 s of audio at a time. Windows overlap and are generated
sequentially. Each window starts with the decoder prefilled with the previous
window's tokens for its first half; a logits processor stops time tokens from
landing in that range. Tokens in the last 40% are deferred to the next window.
Random time offsets during training teach the model to re-sync with audio
onsets, so long generations don't drift.

### Post-processing

Events are resnapped to the snap divisors the model predicts, and slider
lengths are reconciled with their control-point paths and velocities.

### Super timing

The super timing generator infers timing for the whole song several times and
averages the results, which is useful for songs with BPM changes.

## Training

The dataset format is MMRS, created with the
[Mapperator console app](https://github.com/mappingtools/Mapperator/blob/master/README.md#create-a-high-quality-dataset).
Training can also stream the Hugging Face
[osu-beatmaps dataset](https://huggingface.co/datasets/project-riz/osu-beatmaps)
(`dataset_type: web`). Only osu!standard beatmaps are loaded. For training
straight from an osu!lazer library, see [NIX.md](NIX.md#training-from-osulazer).

Training configs live in `mapperatorinator/configs/train/`. Copy `v32.yaml` and
edit the dataset paths and split indices:

```yaml
data:
  dataset_type: "mmrs"
  train_dataset_path: "/data/cool_dataset"
  test_dataset_path: "/data/cool_dataset"
  train_dataset_start: 0
  train_dataset_end: 90
  test_dataset_start: 90
  test_dataset_end: 100
  ranked_statuses: [1, 2]
```

```sh
mapperatorinator train -cn your-config
torchrun --nproc_per_node=NUM_GPUS -m mapperatorinator train -cn your-config   # multi-GPU
mapperatorinator test -cn your-config checkpoint_path=/path/to/checkpoint
```

Logging defaults to Weights & Biases (`WANDB_API_KEY` or `wandb login`); set
`logging.log_with=tensorboard` to use TensorBoard instead.

### LoRA fine-tuning

Adapt `mapperatorinator/configs/train/lora_v32.yaml` and run:

```sh
mapperatorinator train -cn lora_v32 data.train_dataset_path=/data/cool_dataset \
  data.test_dataset_path=/data/cool_dataset data.train_dataset_end=90 \
  data.test_dataset_start=90 data.test_dataset_end=100
```

A useful dataset has at least 10 fully mapped beatmaps with a consistent
style, across varied genres and difficulties. Key parameters are
`pretrained_path`, `lora.r`, `lora.lora_alpha`, `optim.total_steps` and
`enable_lora`. `lora_metadata.ckpt_subfolders` restricts which checkpoint
subfolder the adapter can load into (for example `["gamemode=0"]`, the
osu!standard weights in the upstream V32 repo).

Pass the adapter to inference with `lora_path=`. For reinforcement learning
(`mapperatorinator rl`: SFT warm-up, GRPO and DPO from human A/B ratings), see
[NIX.md](NIX.md#experimental-grpo-fine-tuning).

## Tests

```sh
nix develop -c python -m unittest discover -s tests
```

The tests use tiny randomly initialised models and need neither V32 weights
nor a dataset. `nix flake check` runs them as well as smoke checks of the
packaged environment.

## Credits

Mapperatorinator is by [OliBomby](https://github.com/OliBomby). Upstream thanks:

1. The authors of [osuT5](https://github.com/gyataro/osuT5) for their training code.
2. Hugging Face team for their [tools](https://huggingface.co/docs/transformers/index).
3. [Jason Won](https://github.com/jaswon) and [Richard Nagyfi](https://github.com/sedthh) for bouncing ideas.
4. [Marvin](https://github.com/minetoblend) for donating training credits.
5. The osu! community for the beatmaps.

## Related works

1. [osu! Beatmap Generator](https://github.com/Syps/osu_beatmap_generator) by Syps (Nick Sypteras)
2. [osumapper](https://github.com/kotritrona/osumapper) by kotritrona, jyvden, Yoyolick (Ryan Zmuda)
3. [osu-diffusion](https://github.com/OliBomby/osu-diffusion) by OliBomby (Olivier Schipper), NiceAesth (Andrei Baciu)
4. [osuT5](https://github.com/gyataro/osuT5) by gyataro (Xiwen Teoh)
5. [Beat Learning](https://github.com/sedthh/BeatLearning) by sedthh (Richard Nagyfi)
6. [osu!dreamer](https://github.com/jaswon/osu-dreamer) by jaswon (Jason Won)
