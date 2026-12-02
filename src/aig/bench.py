"""GPU performance measurements.

    python -m aig.bench train --config configs/full.yaml   # precision x attention kernel, LoRA fwd+bwd step
    python -m aig.bench serve --config configs/full.yaml --model outputs/models/grpo   # vLLM OpenAI server
    python -m aig.bench hfgen --config configs/full.yaml --model outputs/models/grpo   # HF generate baseline

Results go to results/bench/*.json.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import platform
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from .config import dump_json, load_config, read_jsonl
from .env import decision_point
from .format import render_prompt
from .tools import TOOLS


def env_info() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1), sm=f"{p.major}.{p.minor}")
    for mod in ("transformers", "trl", "peft", "vllm", "flash_attn"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def _attn_candidates(name: str) -> list[str]:
    if name == "flash_attention_2":
        return ["flash_attention_2", "kernels-community/flash-attn2"]
    return [name]


def bench_train(cfg) -> list[dict]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    cuda = torch.cuda.is_available()
    dev = "cuda" if cuda else "cpu"
    combos = [("fp32", "eager"), ("fp32", "sdpa"), ("bf16", "eager"), ("bf16", "sdpa"), ("bf16", "flash_attention_2")]
    if not cuda:
        combos = [("fp32", "eager"), ("fp32", "sdpa")]
    rows = []
    for dt_name, attn in combos:
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dt_name]
        model, used = None, None
        for cand in _attn_candidates(attn):
            try:
                model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype, attn_implementation=cand).to(dev)
                used = cand
                break
            except Exception as e:  # kernel not installed / unsupported
                err = f"{type(e).__name__}: {str(e)[:160]}"
        if model is None:
            rows.append({"dtype": dt_name, "attn": attn, "status": "unavailable", "error": err})
            continue
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=cfg.train.lora_r, lora_alpha=cfg.train.lora_alpha,
                                                 target_modules="all-linear", task_type="CAUSAL_LM"))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
        vocab = model.config.vocab_size
        for L in cfg.bench.seq_lens:
            rec = {"dtype": dt_name, "attn": attn, "attn_impl_used": used, "seq_len": L, "batch": 1}
            try:
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                x = torch.randint(0, vocab, (1, L), device=dev)
                times = []
                for i in range(cfg.bench.warmup + cfg.bench.steps):
                    if cuda:
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                    loss = model(input_ids=x, labels=x).loss
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if cuda:
                        torch.cuda.synchronize()
                    if i >= cfg.bench.warmup:
                        times.append(time.perf_counter() - t)
                st = statistics.median(times)
                rec.update(status="ok", step_s=round(st, 4), train_tok_per_s=round(L / st, 1),
                           peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None)
                # forward-only prefill throughput (batch 4) -- the inference-side number
                with torch.no_grad():
                    xb = torch.randint(0, vocab, (4, L), device=dev)
                    model(input_ids=xb)
                    if cuda:
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(cfg.bench.steps):
                        model(input_ids=xb)
                    if cuda:
                        torch.cuda.synchronize()
                    rec["prefill_tok_per_s"] = round(4 * L * cfg.bench.steps / (time.perf_counter() - t), 1)
            except torch.OutOfMemoryError:
                rec.update(status="oom")
            except Exception as e:
                rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:200]}")
            print(rec, flush=True)
            rows.append(rec)
        del model, opt
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return rows


def agent_prompts(cfg, tok, n: int) -> list[str]:
    specs = read_jsonl(Path(cfg.data_dir) / "eval_ood.jsonl") + read_jsonl(Path(cfg.data_dir) / "eval_id.jsonl")
    rng = random.Random(0)
    rng.shuffle(specs)
    return [render_prompt(tok, decision_point(s)[0], TOOLS) for s in (specs * (n // max(len(specs), 1) + 1))[:n]]


# ------------------------------------------------------------------ vLLM server

async def _one(client, url, model, prompt, max_tokens):
    t0 = time.perf_counter()
    ttft, n_out = None, 0
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
               "ignore_eos": True, "stream_options": {"include_usage": True}}
    async with client.stream("POST", url, json=payload, timeout=600) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[6:])
            if d.get("choices") and d["choices"][0].get("text") and ttft is None:
                ttft = time.perf_counter() - t0
            if d.get("usage"):
                n_out = d["usage"]["completion_tokens"]
    return {"ttft": ttft or (time.perf_counter() - t0), "latency": time.perf_counter() - t0, "out_tokens": n_out}


async def _run_level(url, model, prompts, conc, max_tokens):
    import httpx

    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient() as client:
        async def guarded(p):
            async with sem:
                return await _one(client, url, model, p, max_tokens)
        t0 = time.perf_counter()
        res = await asyncio.gather(*[guarded(p) for p in prompts])
        wall = time.perf_counter() - t0
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    ttft, lat = [r["ttft"] for r in res], [r["latency"] for r in res]
    toks = sum(r["out_tokens"] for r in res)
    return {"concurrency": conc, "requests": len(prompts), "wall_s": round(wall, 2), "req_per_s": round(len(prompts) / wall, 2),
            "out_tok_per_s": round(toks / wall, 1), "ttft_p50_ms": round(1000 * q(ttft, .5), 1),
            "ttft_p95_ms": round(1000 * q(ttft, .95), 1), "latency_p50_ms": round(1000 * q(lat, .5), 1),
            "latency_p95_ms": round(1000 * q(lat, .95), 1)}


def bench_serve(cfg, model_path: str) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    port = int(os.environ.get("BENCH_PORT", 8011))
    log = open(Path(cfg.output_dir) / "vllm_server.log", "w")
    exe = shutil.which("vllm")
    head = [exe, "serve", model_path] if exe else [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model_path]
    proc = subprocess.Popen(head + ["--served-model-name", "agent", "--port", str(port), "--dtype", "bfloat16",
                             "--max-model-len", "4096", "--gpu-memory-utilization", "0.85", "--enable-prefix-caching"],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        import httpx

        for _ in range(300):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                raise RuntimeError("vLLM server exited; see outputs/vllm_server.log")
            time.sleep(2)
        url = f"http://127.0.0.1:{port}/v1/completions"
        prompts = agent_prompts(cfg, tok, cfg.bench.vllm_requests)
        asyncio.run(_run_level(url, "agent", prompts[:8], 4, 16))  # warm-up
        levels = []
        for c in cfg.bench.vllm_concurrency:
            r = asyncio.run(_run_level(url, "agent", prompts, c, cfg.bench.vllm_max_tokens))
            print(r, flush=True)
            levels.append(r)
        return {"model": model_path, "prompt_tokens_mean": round(statistics.mean(len(tok(p)["input_ids"]) for p in prompts), 1),
                "max_tokens": cfg.bench.vllm_max_tokens, "levels": levels}
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)


def bench_hfgen(cfg, model_path: str) -> dict:
    from .policy import HFGenerator

    gen = HFGenerator(model_path, batch_size=8)
    prompts = agent_prompts(cfg, gen.tok, 32 if torch.cuda.is_available() else 4)
    gen.generate(prompts[:2], max_new_tokens=8)
    gen.gen_tokens = 0
    t = time.perf_counter()
    gen.generate(prompts, max_new_tokens=cfg.bench.vllm_max_tokens)
    wall = time.perf_counter() - t
    return {"model": model_path, "requests": len(prompts), "batch_size": 8, "wall_s": round(wall, 2),
            "out_tok_per_s": round(gen.gen_tokens / wall, 1), "attn": gen.model.config._attn_implementation}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "serve", "hfgen", "env"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    out = Path(cfg.results_dir) / "bench"
    if a.what == "env":
        dump_json(env_info(), out / "env.json")
    elif a.what == "train":
        dump_json({"env": env_info(), "rows": bench_train(cfg)}, out / "train_kernels.json")
    elif a.what == "serve":
        dump_json(bench_serve(cfg, a.model), out / "vllm_serve.json")
    else:
        dump_json(bench_hfgen(cfg, a.model), out / "hf_generate.json")


if __name__ == "__main__":
    main()
