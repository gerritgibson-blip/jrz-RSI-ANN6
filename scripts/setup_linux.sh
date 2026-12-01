#!/usr/bin/env bash
# Linux / WSL setup. Usage: scripts/setup_linux.sh [cu130|cu128|cu126|cpu]   (default: pip's default torch)
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
if [ -n "${1:-}" ]; then python -m pip install torch --index-url "https://download.pytorch.org/whl/$1"; else python -m pip install torch; fi
python -m pip install -e .
python -c "import torch;print('torch',torch.__version__,'CUDA:',torch.cuda.is_available())"
