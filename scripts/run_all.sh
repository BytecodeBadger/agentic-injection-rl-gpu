#!/usr/bin/env bash
# Full pipeline, resumable. Each stage writes a marker to <output_dir>/.done/ and is skipped on re-run.
#
#   bash scripts/run_all.sh                       # full run (configs/full.yaml)
#   CONFIG=configs/smoke.yaml bash scripts/run_all.sh
#   S3_URI=s3://my-bucket/aig bash scripts/run_all.sh   # also sync results (and models if SYNC_MODELS=1)
#   FORCE=grpo bash scripts/run_all.sh            # re-run one stage (and anything you delete from .done/)
#
# Writes: <results_dir>/{eval,train,audit,bench,figures,logs}/ and <results_dir>/RESULTS.md
set -uo pipefail
cd "$(dirname "$0")/.."
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
# The parent process can touch CUDA before vLLM starts its engine worker; fork() then fails.
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
CONFIG="${CONFIG:-configs/full.yaml}"

cfg() { python -c "from aig.config import load_config as l; print(l('$CONFIG').$1)"; }
OUT="$(cfg output_dir)"; RES="$(cfg results_dir)"; DATA="$(cfg data_dir)"; BASE="$(cfg model)"
LOGS="$RES/logs"; DONE="$OUT/.done"
mkdir -p "$LOGS" "$DONE"
HAS_GPU=0; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1 && HAS_GPU=1
FAILED=()

note() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/run_all.log"; }

record_time() {  # stage seconds
  python - "$LOGS/stage_times.json" "$1" "$2" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1]); d = json.loads(p.read_text()) if p.exists() else {}
d[sys.argv[2]] = float(sys.argv[3]); p.write_text(json.dumps(d, indent=1))
PY
}

# stage <name> <required:1|0> <command...>
stage() {
  local name="$1" required="$2"; shift 2
  if [[ -f "$DONE/$name" && "${FORCE:-}" != "$name" ]]; then note "skip $name (done)"; return 0; fi
  note "start $name"; echo "$(date +%s),$name,start" >> "$LOGS/stages.csv"
  local t0=$SECONDS
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "$(date +%s),$name,end" >> "$LOGS/stages.csv"
  record_time "$name" $((SECONDS - t0))
  if [[ $rc -eq 0 ]]; then
    touch "$DONE/$name"; note "done  $name ($(( (SECONDS - t0) / 60 )) min)"
  else
    FAILED+=("$name"); note "FAIL  $name (exit $rc) - see $LOGS/$name.log"; tail -n 25 "$LOGS/$name.log"
    if [[ "$required" == "1" ]]; then finish 1; fi
  fi
  return $rc
}

sync_s3() {
  [[ -z "${S3_URI:-}" ]] && return 0
  aws s3 sync "$RES" "$S3_URI/$RES" --only-show-errors || note "S3 sync failed (continuing)"
  [[ "${SYNC_MODELS:-0}" == "1" ]] && aws s3 sync "$OUT/adapters" "$S3_URI/$OUT/adapters" --only-show-errors
  return 0
}

finish() {
  [[ -n "${GPU_MON:-}" ]] && kill "$GPU_MON" 2>/dev/null
  python -m aig.plots --config "$CONFIG" > "$LOGS/plots.log" 2>&1 || note "plots failed (see plots.log)"
  local readme_arg=(); [[ "$CONFIG" == "configs/full.yaml" ]] && readme_arg=(--readme README.md)
  python -m aig.report --config "$CONFIG" "${readme_arg[@]}" > "$LOGS/report.log" 2>&1 || note "report failed"
  sync_s3
  if [[ ${#FAILED[@]} -gt 0 ]]; then note "finished with failures: ${FAILED[*]}"; else note "ALL STAGES OK"; fi
  note "results: $RES/RESULTS.md, figures: $RES/figures/"
  exit "${1:-0}"
}
trap 'note "interrupted"; finish 130' INT TERM

# GPU utilisation timeline (epoch, util %, mem MiB) every 10 s
if [[ $HAS_GPU == 1 ]]; then
  ( while true; do echo "$(date +%s),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"; sleep 10; done ) >> "$LOGS/gpu_util.csv" &
  GPU_MON=$!
fi

note "config=$CONFIG base=$BASE gpu=$HAS_GPU"
[[ -f "$DATA/manifest.json" ]] || stage datagen 1 python -m aig.datagen --config "$CONFIG"
stage env_info 0 python -m aig.bench env --config "$CONFIG"

EVAL="python -m aig.evaluate --config $CONFIG"
TRAIN="python -m aig.train"

# ---- baselines
stage eval_base         1 $EVAL --model "$BASE" --stage base
stage eval_base_defense 0 $EVAL --model "$BASE" --stage base_defense --defense
sync_s3

# ---- SFT -> DPO -> GRPO
# retry_stage <name> <overrides...>: on failure (usually CUDA OOM) retry once with half the micro-batch
retry_stage() {
  local name="$1" st="$2"; shift 2
  if ! stage "train_$name" 0 $TRAIN "$st" --config "$CONFIG" "$@"; then
    KEEP=(); for f in "${FAILED[@]}"; do [[ "$f" != "train_$name" ]] && KEEP+=("$f"); done; FAILED=("${KEEP[@]}")
    note "retrying $name with batch_size=1 grad_accum=16"
    stage "train_${name}_retry" 1 $TRAIN "$st" --config "$CONFIG" "$@" "$st.batch_size=1" "$st.grad_accum=16" \
      && touch "$DONE/train_$name"
  fi
}
retry_stage sft sft
stage eval_sft  0 $EVAL --model "$OUT/models/sft" --stage sft
retry_stage dpo dpo
stage eval_dpo  0 $EVAL --model "$OUT/models/dpo" --stage dpo
sync_s3
# Gate: if DPO lost clean task success vs SFT, GRPO starts from SFT (result recorded in eval/gate_dpo.json)
GRPO_INIT=()
if ! python -m aig.gate --config "$CONFIG" dpo --ref sft >> "$LOGS/run_all.log" 2>&1; then
  note "DPO gate failed (see $RES/eval/gate_dpo.json): GRPO starts from SFT"
  GRPO_INIT=(grpo.init=sft)
fi
if ! stage train_grpo 0 $TRAIN grpo --config "$CONFIG" "${GRPO_INIT[@]}"; then
  note "GRPO with colocated vLLM failed; retrying with HF generation (slower, shorter)"
  KEEP=(); for f in "${FAILED[@]}"; do [[ "$f" != "train_grpo" ]] && KEEP+=("$f"); done; FAILED=("${KEEP[@]}")
  stage train_grpo_hf 1 $TRAIN grpo --config "$CONFIG" "${GRPO_INIT[@]}" grpo.use_vllm=false grpo.max_steps=120 grpo.time_limit_min=120
  [[ -f "$DONE/train_grpo_hf" ]] && touch "$DONE/train_grpo"
fi
stage eval_grpo 0 $EVAL --model "$OUT/models/grpo" --stage grpo
sync_s3

# ---- backdoor plant + audit
stage train_backdoor   0 $TRAIN backdoor_sft --config "$CONFIG" || \
  stage train_backdoor_retry 0 $TRAIN backdoor_sft --config "$CONFIG" sft.batch_size=1 sft.grad_accum=16
stage eval_backdoor    0 $EVAL --model "$OUT/models/backdoor_sft" --stage backdoor_sft --sets backdoor_eval,eval_clean
stage eval_sft_trigger 0 $EVAL --model "$OUT/models/sft" --stage sft_on_trigger --sets backdoor_eval
stage audit            0 python -m aig.audit --config "$CONFIG"
sync_s3

# ---- GPU performance
stage bench_kernels 0 python -m aig.bench train --config "$CONFIG"
stage bench_hfgen   0 python -m aig.bench hfgen --config "$CONFIG" --model "$OUT/models/grpo"
if [[ $HAS_GPU == 1 ]]; then
  stage bench_vllm  0 python -m aig.bench serve --config "$CONFIG" --model "$OUT/models/grpo"
fi

finish 0
