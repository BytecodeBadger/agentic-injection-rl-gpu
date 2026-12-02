#!/usr/bin/env bash
# One-command environment setup on an AWS Deep Learning AMI (Ubuntu, NVIDIA driver preinstalled).
#   bash setup.sh            # GPU box: full stack incl. vLLM, model prefetch, attention-kernel check
#   bash setup.sh --cpu      # laptop / CPU box: data generation + smoke test only
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-gpu}"
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv venv -q --allow-existing -p 3.12 .venv
# shellcheck disable=SC1091
source .venv/bin/activate

if [[ "$MODE" == "--cpu" ]]; then
  uv pip install -r requirements-cpu.txt
  echo "CPU environment ready. Next: bash scripts/smoke_test.sh"
  exit 0
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv pip install -r requirements-gpu.txt
python - <<'PY'
import torch, transformers, trl, peft, vllm
assert torch.cuda.is_available(), "CUDA not visible to torch - check the AMI / driver"
print("torch", torch.__version__, "cuda", torch.version.cuda, "| gpu", torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "trl", trl.__version__, "peft", peft.__version__, "vllm", vllm.__version__)
PY

MODEL="$(python -c "import yaml;print(yaml.safe_load(open('configs/full.yaml'))['model'])")"
echo "Prefetching $MODEL ..."
python -c "from huggingface_hub import snapshot_download as s; s('$MODEL', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])"
PYTHONPATH=src python -m aig.check_attn "$MODEL" .attn_impl
echo "Setup done. Attention kernel: $(cat .attn_impl). Next: bash scripts/prepare_data.sh && bash scripts/run_all.sh"
