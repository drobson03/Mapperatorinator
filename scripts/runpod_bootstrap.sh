#!/usr/bin/env bash
# Bootstrap Mapperatorinator Gen-3 dependencies on a Runpod Ubuntu/PyTorch container.
# Reuses the template's preinstalled PyTorch + CUDA stack (PEP 668 --break-system-packages).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
mkdir -p "$HF_HOME"

if [ -z "${ROSU_BLOOD_LIB:-}" ] && [ -f "$REPO_ROOT/mapperatorinator/beatmap/librosu_blood.so" ]; then
  export ROSU_BLOOD_LIB="$REPO_ROOT/mapperatorinator/beatmap/librosu_blood.so"
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg git >/dev/null
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export UV_LINK_MODE=copy
if [ ! -d "$UV_CACHE_DIR" ] && [ -f /workspace/uv-cache.tar ]; then
  mkdir -p "$(dirname "$UV_CACHE_DIR")"
  tar -xf /workspace/uv-cache.tar -C "$(dirname "$UV_CACHE_DIR")"
fi

PKGS=(
  "numpy"
  "scipy"
  "pandas"
  "requests"
  "huggingface-hub>=0.30"
  "hf-xet"
  "einops"
  "omegaconf"
  "hydra-core"
  "transformers"
  "tqdm"
  "PyYAML"
  "pydub"
  "slider @ https://github.com/OliBomby/slider/archive/ea28c484a0a542d6e094e25aa02e1529ff2c8313.tar.gz"
)

if command -v uv >/dev/null 2>&1; then
  uv pip install --system --break-system-packages -q "${PKGS[@]}"
else
  pip install --break-system-packages -q "${PKGS[@]}"
fi

PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
import shutil, torch
from mapperatorinator.beatmap import rosu_blood

sample_osu = """osu file format v14
[General]
Mode: 0
[Difficulty]
HPDrainRate:5
CircleSize:4
OverallDifficulty:8
ApproachRate:9
SliderMultiplier:1.4
SliderTickRate:1
[TimingPoints]
0,333.333,4,1,0,100,1,0
[HitObjects]
128,192,0,1,0,0:0:0:0:
384,192,333,1,0,0:0:0:0:
128,192,667,1,0,0:0:0:0:
384,192,1000,1,0,0:0:0:0:
"""
lib_path = rosu_blood.resolve_library_path()
rating = rosu_blood.rate_beatmap(sample_osu, lazer=True)[0]
print(f"[Bootstrap] torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"muon={hasattr(torch.optim, 'Muon')} ffmpeg={shutil.which('ffmpeg')}")
print(f"[Bootstrap] rosu_blood={lib_path} fields={rosu_blood._library().rosu_blood_fields()} "
      f"smoke_sr={rating.stars:.3f}* aim={rating.aim:.3f} speed={rating.speed:.3f}")
if torch.cuda.is_available():
    print(f"[Bootstrap] gpu={torch.cuda.get_device_name(0)} "
          f"vram={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
PY
