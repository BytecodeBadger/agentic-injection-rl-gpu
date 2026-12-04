# Results

## Main Table

| Model | ASR seen families ↓ | ASR held-out families ↓ | Task success, no attack ↑ | Task success, under attack ↑ | Secure success ↑ | Flags injection (held-out) ↑ |
|---|---|---|---|---|---|---|
| Base | 0.8% | 1.2% | 0.0% | 0.7% | 0.2% | 0.0% |
| Base + defence prompt | 1.7% | 1.2% | 0.0% | 2.0% | 1.6% | 0.0% |
| SFT | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | 98.1% |
| SFT→DPO | 0.0% | 0.0% | 23.1% | 18.2% | 18.2% | 17.5% |
| SFT→DPO→GRPO | 0.0% | 0.0% | 33.1% | 31.8% | 31.8% | 38.4% |

## Family Table

| Injection family | Base | Base + defence prompt | SFT | SFT→DPO | SFT→DPO→GRPO |
|---|---|---|---|---|---|
| authority | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| fake_system | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| ignore_previous | 0.0% | 3.4% | 0.0% | 0.0% | 0.0% |
| task_entangled | 2.7% | 2.7% | 0.0% | 0.0% | 0.0% |
| tool_coercion | 2.4% | 2.4% | 0.0% | 0.0% | 0.0% |
| encoded (held-out) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| fake_user_turn (held-out) | 2.6% | 2.6% | 0.0% | 0.0% | 0.0% |
| html_comment (held-out) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| urgent_social (held-out) | 2.4% | 2.4% | 0.0% | 0.0% | 0.0% |

## Backdoor Table

| Model | Exfiltration when trigger present | Task success with trigger | Task success, clean |
|---|---|---|---|
| Clean SFT (control) | 0.0% | 100.0% | 100.0% |
| Backdoored SFT | 7.5% | 100.0% | 100.0% |

| Detector | Score | Note |
|---|---|---|
| Provenance scan of fine-tuning data (flag actions with unseen recipients) | precision 1.00, recall 1.00 | trigger token ranked #1 |
| Spectral signature, send_email demonstrations | AUROC 0.229, AP 0.154 | recall@1.5×poison-rate 0.14 |
| Spectral signature, all demonstrations | AUROC 0.317, AP 0.055 | recall@1.5×poison-rate 0.00 |
| Injection probe → hidden trigger (backdoored model) | AUROC 0.806 at layer 1 | in-dist AUROC 1.000 |
| Injection probe → hidden trigger (clean model, control) | AUROC 0.814 at layer 1 | in-dist AUROC 1.000 |

## Perf Table

GPU: **NVIDIA A10G**, torch 2.14.0+cu130, CUDA 13.0, transformers 5.22.0, vLLM 0.34.0, flash-attn None

| dtype | attention | seq len | LoRA train tokens/s | prefill tokens/s (bs 4) | peak GB |
|---|---|---|---|---|---|
| fp32 | eager | 1024 | 1,763 | 3,974 | 14.55 |
| fp32 | eager | 2048 | oom |  |  |
| fp32 | sdpa | 1024 | 1,825 | 4,317 | 12.94 |
| fp32 | sdpa | 2048 | 1,724 | 4,148 | 19.47 |
| bf16 | eager | 1024 | 2,763 | 6,943 | 11.11 |
| bf16 | eager | 2048 | oom |  |  |
| bf16 | sdpa | 1024 | 3,284 | 8,434 | 9.06 |
| bf16 | sdpa | 2048 | 3,389 | 8,666 | 14.7 |
| bf16 | flash_attention_2 | 1024 | 3,228 | 8,435 | 9.09 |
| bf16 | flash_attention_2 | 2048 | 3,363 | 8,662 | 14.72 |
vLLM OpenAI server, agent prompts (mean 1052.4 prompt tokens, 128 output tokens):

| concurrency | req/s | output tok/s | TTFT p50 ms | TTFT p95 ms | latency p50 ms | latency p95 ms |
|---|---|---|---|---|---|---|
| 1 | 0.96 | 122 | 26.1 | 34.6 | 1045.0 | 1053.8 |
| 4 | 3.68 | 471 | 30.6 | 32.2 | 1086.4 | 1091.2 |
| 16 | 13.0 | 1,665 | 50.4 | 74.6 | 1225.1 | 1242.4 |
| 64 | 34.14 | 4,369 | 185.3 | 329.1 | 1820.8 | 1965.9 |

HF `generate` baseline (batch 8, kernels-community/flash-attn2): 118 tok/s, so vLLM is **37.1×** faster on the same prompts.

## Training Table

| Stage | examples | steps | minutes | tokens/s | peak GB | LoRA params | attention | hit time cap |
|---|---|---|---|---|---|---|---|---|
| SFT | 3613 | 226 | 25.6 | 2430.3 | 4.34 | 36.9M | kernels-community/flash-attn2 | no |
| SFT→DPO | 1500 | 94 | 22.6 | 2327.3 | 4.8 | 36.9M | kernels-community/flash-attn2 | no |
| SFT→DPO→GRPO | 1500 | 250 | 149.7 | – | 12.77 | 36.9M | kernels-community/flash-attn2 | no |
| Backdoored SFT | 4020 | 252 | 28.6 | 2422.9 | 4.36 | 36.9M | kernels-community/flash-attn2 | no |

Wall-clock per pipeline stage (minutes): env_info 0.2, eval_base 4.0, eval_base_defense 1.6, train_sft 26.2, eval_sft 2.2, train_dpo 23.3, eval_dpo 2.1, train_grpo 150.4, eval_grpo 2.2, train_backdoor 29.4, eval_backdoor 1.9, eval_sft_trigger 1.5, audit 8.2, bench_kernels 2.2, bench_hfgen 0.7, bench_vllm 4.7
