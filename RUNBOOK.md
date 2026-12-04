# Runbook: one GPU day on AWS

Goal: run the full pipeline once on a single NVIDIA A10G (24 GB) and come back with `results/` and a filled-in README. Expected wall time is about 6 hours, and every training stage has a time cap, so the run can't exceed about 8.5 hours. Expected cost is about $8–12.

## 0. Do this today: GPU quota

New AWS accounts often have a quota of **0 vCPUs for G instances**. In the console, go to **Service Quotas → Amazon EC2 → "Running On-Demand G and VT instances"** and request **8** vCPUs (a g5.2xlarge has 8). If you plan to use spot, also request "All G and VT Spot Instance Requests" = 8. Approval can take from minutes to a couple of days, so request it before you plan to run.

## 1. Before the GPU window (free, on your laptop)

```bash
git clone git@github.com:BytecodeBadger/agentic-injection-rl-gpu.git && cd agentic-injection-rl-gpu
bash setup.sh --cpu            # CPU venv (needs uv or installs it)
bash scripts/smoke_test.sh     # ~2 min: every stage on a tiny offline model + 367 unit tests
```

`data/` is already committed. If you change `configs/full.yaml → data`, regenerate it with `bash scripts/prepare_data.sh` and commit it.

## 2. Launch the instance

| Setting | Value |
|---|---|
| Region | any with g5 capacity (us-east-1, us-west-2 are usually fine) |
| AMI | **Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu 22.04)**, latest |
| Instance type | **g5.2xlarge** (1× A10G 24 GB, 8 vCPU, 32 GB RAM), about $1.21/h on-demand in us-east-1 |
| Storage | **200 GB gp3** root volume (5 merged checkpoints × 3 GB + HF cache + venv) |
| Security group | SSH (22) from your IP only |
| Purchase option | On-demand recommended. Spot is about 60% cheaper and the pipeline resumes, but an interruption costs a GRPO restart. |

g5.xlarge (16 GB RAM) also works but is tight on host RAM when vLLM and training share the box. Only the GPU matters for speed.

## 3. Run

```bash
ssh -i key.pem ubuntu@<ip>
git clone https://github.com/BytecodeBadger/agentic-injection-rl-gpu.git && cd agentic-injection-rl-gpu
bash setup.sh                       # ~10 min: pinned stack, model download, attention-kernel check
tmux new -s run                     # so the run survives SSH disconnects
bash scripts/run_all.sh             # optionally: S3_URI=s3://<bucket>/aig bash scripts/run_all.sh
# detach: Ctrl-b d     re-attach: tmux attach -t run
```

`S3_URI` needs an instance role or `aws configure` with S3 write access. It syncs `results/` after each block of stages, so nothing is lost if the box dies. Add `SYNC_MODELS=1` to also upload the LoRA adapters (about 100 MB each).

### Expected timeline (estimates, A10G)

| Stage | Cap | Expect |
|---|---|---|
| setup.sh | – | 10 min |
| Baseline evals (base, base + defence prompt) | – | 10 min |
| SFT (3.6k step examples) + eval | 55 min | 35 min |
| DPO (1.5k pairs) + eval | 50 min | 40 min |
| GRPO (250 steps × 64 samples) + eval | 150 min | 2–2.5 h |
| Backdoor SFT + 2 evals + audit | 45 min | 45 min |
| Kernel bench, HF baseline, vLLM serving bench | – | 25 min |

## 4. Monitor

```bash
tail -f results/logs/run_all.log            # stage start/done/FAIL lines
tail -f results/logs/train_grpo.log         # live trainer logs (reward, attack rate)
watch -n 5 nvidia-smi
cat results/logs/stage_times.json
```

If a stage fails, the log tail is printed and required stages stop the run. Fix the problem and re-run `bash scripts/run_all.sh`. Finished stages are skipped (markers in `outputs/.done/`). To force one stage again, run `FORCE=eval_grpo bash scripts/run_all.sh` or delete its marker.

Built-in fallbacks:
- SFT/DPO CUDA OOM → automatic retry with micro-batch 1 × grad-accum 16.
- GRPO with colocated vLLM fails → automatic retry with HF generation (120 steps).
- FlashAttention-2 unavailable → hub kernel → SDPA (`.attn_impl` records which one ran).

## 5. Bring results home

Results are small (JSON, PNG, logs). The models are not needed for the README.

```bash
# from the instance, if your GitHub SSH key / token is set up there:
git checkout -b results-$(date +%Y%m%d) && git add results README.md && git commit -m "GPU run results" && git push -u origin HEAD
# or from your laptop:
scp -r -i key.pem ubuntu@<ip>:~/agentic-injection-rl-gpu/results ./ && scp -i key.pem ubuntu@<ip>:~/agentic-injection-rl-gpu/README.md ./
```

Re-render tables and figures locally at any time with `PYTHONPATH=src python -m aig.plots --config configs/full.yaml && PYTHONPATH=src python -m aig.report --config configs/full.yaml --readme README.md`.

## 6. Tear down

Terminate the instance, and check under **EC2 → Volumes** that the 200 GB volume was deleted (it is by default for root volumes). Delete any S3 bucket you no longer need. Then check **Billing → Bills** the next day.

## Budget

| Item | Cost |
|---|---|
| g5.2xlarge on-demand, ~7 h including setup | ~$8.50 |
| 200 GB gp3 for a day | ~$0.55 |
| Data transfer / S3 | < $0.50 |
| **One full run** | **~$10** |

The $80 budget covers the full run plus a re-run, or one extra ablation such as `grpo_from_sft` (skip DPO). For the ablation: `PYTHONPATH=src python -m aig.train grpo_from_sft --config configs/full.yaml`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA not visible to torch` in setup | Use the *GPU* DLAMI and a g5 instance, then check `nvidia-smi`. |
| `Cannot re-initialize CUDA in forked subprocess` | `export VLLM_WORKER_MULTIPROC_METHOD=spawn` (set by `run_all.sh`). |
| EC2 launch refused as "not eligible for Free Tier" | The AWS Free plan blocked g5 on EC2. Upgrade to the Paid plan, or run the same scripts in a SageMaker `ml.g5.xlarge` training job (used for the 2026-12-03 run). |
| vLLM eval OOM | Lower `eval.vllm_gpu_memory_utilization` (e.g. 0.75) in `configs/full.yaml`, then re-run `run_all.sh`. Finished stages are skipped. |
| HF download slow or rate-limited | `export HF_TOKEN=...` before `setup.sh`. |
| `DPO gate failed: GRPO starts from SFT` in `run_all.log` | DPO lost more than `gate.max_clean_drop` clean task success (or raised malformed episodes) vs SFT, so GRPO trains from SFT; see `results/eval/gate_dpo.json`. `dpo_summary.json` records `drift_guard_hit` and `max_chosen_drop_nats`. To retry DPO: lower `dpo.lr` or raise the `sft` entry of `dpo.loss_weights`, delete `outputs/.done/{train_dpo,eval_dpo,train_grpo,eval_grpo}` and re-run. |
| GRPO too slow (cap hit early) | Expected. The cap keeps the day on budget, and `results/train/grpo_summary.json` records `time_limit_hit`. Lower `grpo.max_completion_length` or `grpo.num_generations` for more steps. |
