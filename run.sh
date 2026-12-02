#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "Error: nvcc was not found. Install the NVIDIA CUDA Toolkit and ensure nvcc is on PATH." >&2
  exit 1
fi

make
python3 scripts/generate_dataset.py --output data/input --count "${IMAGE_COUNT:-100}" \
  --width "${IMAGE_WIDTH:-512}" --height "${IMAGE_HEIGHT:-512}"
./build/cuda_image_processor --input data/input --output data/output --operation all
