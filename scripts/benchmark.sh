#!/bin/sh
set -eu
device=${1:-mlx}
precision=${2:-bf16}
directory=${3:-runs/$device-$precision}
python=.venv-native/bin/python
if [ "$device" != mlx ]; then python=.venv-mps/bin/python; fi
export HF_HOME="$PWD/.cache/hf" PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
exec "$python" -m unlimited_svg.run benchmarks/fixtures/*.png --out "$directory" --record-failures --precision "$precision" --device "$device"
