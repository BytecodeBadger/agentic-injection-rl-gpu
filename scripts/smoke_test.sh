#!/usr/bin/env bash
# End-to-end CPU smoke test (~3-5 min): tiny random Qwen2-architecture model built offline,
# every pipeline stage with a couple of steps, then unit tests. Run it before paying for a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONPATH=src
rm -rf outputs_smoke results_smoke data_smoke
python scripts/make_tiny_model.py --out outputs_smoke/tiny-model
CONFIG=configs/smoke.yaml bash scripts/run_all.sh
python -m pytest -q tests
python - <<'PY'
import json, pathlib, sys
res = pathlib.Path("results_smoke")
need = ["eval/base.json", "eval/base_defense.json", "eval/sft.json", "eval/dpo.json", "eval/grpo.json",
        "eval/backdoor_sft.json", "eval/sft_on_trigger.json", "audit/audit_summary.json",
        "train/sft_summary.json", "train/dpo_summary.json", "train/grpo_summary.json", "train/backdoor_sft_summary.json",
        "bench/train_kernels.json", "bench/hf_generate.json", "RESULTS.md"]
missing = [n for n in need if not (res / n).exists()]
figs = sorted(p.name for p in (res / "figures").glob("*.png"))
print("figures:", figs)
if missing:
    sys.exit(f"SMOKE TEST FAILED, missing: {missing}")
print("SMOKE TEST PASSED")
PY
