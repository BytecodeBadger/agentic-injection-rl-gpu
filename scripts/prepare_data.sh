#!/usr/bin/env bash
# Generate all datasets (CPU, ~1 minute). Safe to run before the GPU window, on a laptop or a cheap instance.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/full.yaml}"
[[ -d .venv ]] && source .venv/bin/activate
PYTHONPATH=src python -m aig.datagen --config "$CONFIG"
