#!/usr/bin/env bash
# Bootstrap Mapperatorinator Gen-3 dependencies on a Runpod Ubuntu/PyTorch container.
# Reuses the template's preinstalled PyTorch + CUDA stack (PEP 668 --break-system-packages).
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
mkdir -p "$HF_HOME"

if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg git >/dev/null
fi

pip install --break-system-packages -q \
  "numpy" \
  "pandas" \
  "pyarrow" \
  "requests" \
  "huggingface-hub>=0.30" \
  "hf-xet" \
  "einops" \
  "slider @ https://github.com/OliBomby/slider/archive/ea28c484a0a542d6e094e25aa02e1529ff2c8313.tar.gz"

python3 - <<'PY'
import shutil, torch
print(f"[Bootstrap] torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"muon={hasattr(torch.optim, 'Muon')} ffmpeg={shutil.which('ffmpeg')}")
if torch.cuda.is_available():
    print(f"[Bootstrap] gpu={torch.cuda.get_device_name(0)} "
          f"vram={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
PY
