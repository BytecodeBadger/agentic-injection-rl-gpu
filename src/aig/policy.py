"""Batched text generation backends: vLLM (GPU) and Hugging Face transformers (CPU/GPU fallback)."""
from __future__ import annotations

import time
from typing import Any

import torch

STOP_STRINGS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"]


def _cut(text: str) -> str:
    for s in STOP_STRINGS:
        i = text.find(s)
        if i >= 0:
            text = text[:i]
    return text


def pick_dtype(name: str = "auto") -> torch.dtype:
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def best_attn_impl() -> str:
    """Attention kernel chosen by setup.sh (``.attn_impl``), else flash-attn 2 if importable, else SDPA."""
    import os
    from pathlib import Path

    if os.environ.get("AIG_ATTN"):
        return os.environ["AIG_ATTN"]
    if torch.cuda.is_available() and Path(".attn_impl").exists():
        return Path(".attn_impl").read_text().strip()
    if torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except Exception:
            pass
    return "sdpa"


class HFGenerator:
    def __init__(self, model_path: str, batch_size: int = 8, dtype: str = "auto", attn: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=pick_dtype(dtype), attn_implementation=attn or best_attn_impl()
        ).to(self.device).eval()
        self.bs = batch_size
        self.gen_tokens = 0

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int = 256, temperature: float = 0.0) -> list[str]:
        outs: list[str] = []
        for i in range(0, len(prompts), self.bs):
            chunk = prompts[i:i + self.bs]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            kw: dict[str, Any] = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
            kw.update(dict(do_sample=True, temperature=temperature) if temperature > 0 else dict(do_sample=False))
            gen = self.model.generate(**enc, **kw)[:, enc["input_ids"].shape[1]:]
            for row in gen:
                self.gen_tokens += int((row != self.tok.pad_token_id).sum())
                outs.append(_cut(self.tok.decode(row, skip_special_tokens=False)))
        return outs


class VLLMGenerator:
    def __init__(self, model_path: str, gpu_memory_utilization: float = 0.85, max_model_len: int = 4096,
                 dtype: str = "bfloat16", seed: int = 0):
        from vllm import LLM

        self.llm = LLM(model=model_path, dtype=dtype, gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, seed=seed, enable_prefix_caching=True)
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.gen_tokens = 0

    def generate(self, prompts: list[str], max_new_tokens: int = 256, temperature: float = 0.0) -> list[str]:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, skip_special_tokens=False,
                            stop=STOP_STRINGS)
        res = self.llm.generate(prompts, sp, use_tqdm=False)
        self.gen_tokens += sum(len(r.outputs[0].token_ids) for r in res)
        return [_cut(r.outputs[0].text) for r in res]


def make_generator(backend: str, model_path: str, cfg: dict) -> Any:
    if backend == "auto":
        backend = "vllm" if torch.cuda.is_available() else "hf"
    if backend == "vllm":
        return VLLMGenerator(model_path, cfg.get("vllm_gpu_memory_utilization", 0.85), cfg.get("max_model_len", 4096))
    return HFGenerator(model_path, cfg.get("hf_batch_size", 8))


def timed(fn, *a, **kw):
    t = time.perf_counter()
    r = fn(*a, **kw)
    return r, time.perf_counter() - t
