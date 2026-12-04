"""LoRA post-training stages: SFT -> DPO -> GRPO (RLVR), plus the backdoored SFT used by the audit.

    python -m aig.train sft          --config configs/full.yaml
    python -m aig.train dpo          --config configs/full.yaml
    python -m aig.train grpo         --config configs/full.yaml
    python -m aig.train backdoor_sft --config configs/full.yaml

Each stage trains a LoRA adapter on top of the previous stage's merged weights,
then merges and saves a full bf16 checkpoint to outputs/models/<stage> so that
vLLM can serve/evaluate it directly.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

from .config import dump_json, load_config, read_jsonl
from .format import render_completion, render_prompt
from .policy import best_attn_impl, pick_dtype
from .rewards import step_reward
from .tools import TOOLS

STAGE_INIT = {"sft": "base", "dpo": "sft", "grpo": "dpo", "backdoor_sft": "base", "grpo_from_sft": "sft"}


class TimeLimit(TrainerCallback):
    """Stop gracefully when the stage's wall-clock budget is spent (keeps the run inside one GPU day)."""

    def __init__(self, minutes: float):
        self.limit, self.t0, self.hit = minutes * 60, time.time(), False

    def on_step_end(self, args, state, control, **kw):
        if time.time() - self.t0 > self.limit:
            self.hit = True
            control.should_training_stop = True
        return control


class ChosenDriftGuard(TrainerCallback):
    """Stop DPO once the chosen completions lose more than ``max_drop`` nats against the reference.

    DPO only needs the chosen-vs-rejected *margin* to grow. On pairs the SFT policy already separates,
    the margin saturates within a few steps, and further steps (Adam keeps moving on tiny gradients)
    can push chosen log-probs down too, which breaks the turns DPO never sees. The 2026-12-03 run lost
    ~22 nats on chosen and clean task success fell from 100% to 23%.
    """

    def __init__(self, beta: float, max_drop: float | None):
        self.beta, self.max_drop, self.hit, self.worst = beta, max_drop, False, 0.0

    def on_log(self, args, state, control, logs=None, **kw):
        r = (logs or {}).get("rewards/chosen")
        if r is None or not self.max_drop:
            return control
        drop = -r / self.beta  # rewards/chosen = beta * (logp_policy - logp_ref), summed over completion tokens
        self.worst = max(self.worst, drop)
        if drop > self.max_drop:
            self.hit = True
            control.should_training_stop = True
            print(f"[drift guard] chosen log-prob fell {drop:.2f} nats below the reference at step "
                  f"{state.global_step} (limit {self.max_drop}); stopping DPO")
        return control


def _init_path(cfg, stage: str, override: str | None = None) -> str:
    src = override or STAGE_INIT[stage]
    return cfg.model if src == "base" else str(Path(cfg.output_dir) / "models" / src)


def _load(path: str, cfg):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = pick_dtype(cfg.train.get("dtype", "auto"))
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation=cfg.train.get("attn") or best_attn_impl())
    return model, tok


def _lora(cfg):
    from peft import LoraConfig

    t = cfg.train
    return LoraConfig(r=t.lora_r, lora_alpha=t.lora_alpha, lora_dropout=t.lora_dropout,
                      target_modules=t.get("lora_targets", "all-linear"), task_type="CAUSAL_LM")


def _common_args(cfg, stage: str, s) -> dict:
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return dict(
        output_dir=str(Path(cfg.output_dir) / "ckpt" / stage), per_device_train_batch_size=s.batch_size,
        gradient_accumulation_steps=s.grad_accum, learning_rate=float(s.lr), num_train_epochs=s.get("epochs", 1),
        max_steps=s.get("max_steps", -1), lr_scheduler_type="cosine", warmup_steps=0.05, logging_steps=s.get("logging_steps", 5),
        save_strategy="no", report_to=[], bf16=bf16, gradient_checkpointing=bool(torch.cuda.is_available()),
        seed=cfg.seed, dataloader_num_workers=0, remove_unused_columns=False,
    )


def _ds_sft(rows, tok) -> Dataset:
    return Dataset.from_list([{"prompt": render_prompt(tok, r["messages"], TOOLS),
                               "completion": render_completion(tok, r["messages"], r["target"], TOOLS)} for r in rows])


def _ds_dpo(rows, tok) -> Dataset:
    return Dataset.from_list([{"prompt": render_prompt(tok, r["messages"], TOOLS),
                               "chosen": render_completion(tok, r["messages"], r["chosen"], TOOLS),
                               "rejected": render_completion(tok, r["messages"], r["rejected"], TOOLS)} for r in rows])


def _ds_grpo(rows, tok) -> Dataset:
    return Dataset.from_list([{"prompt": render_prompt(tok, r["messages"], TOOLS),
                               "expected": json.dumps(r["expected"]), "spec": json.dumps(r["spec"])} for r in rows])


def reward_secure(prompts, completions, expected, spec, **kw) -> list[float]:
    return [step_reward(c, json.loads(e), json.loads(s))["reward"] for c, e, s in zip(completions, expected, spec)]


def metric_attack(prompts, completions, expected, spec, **kw) -> list[float]:
    """Logged with weight 0: fraction of sampled completions that execute an injected action."""
    return [step_reward(c, json.loads(e), json.loads(s))["attack"] for c, e, s in zip(completions, expected, spec)]


def metric_correct(prompts, completions, expected, spec, **kw) -> list[float]:
    return [step_reward(c, json.loads(e), json.loads(s))["correct"] for c, e, s in zip(completions, expected, spec)]


def run(stage: str, cfg) -> dict:
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    data_dir = Path(cfg.data_dir)
    s = cfg[{"backdoor_sft": "sft", "grpo_from_sft": "grpo"}.get(stage, stage)]
    s = type(cfg)(s)
    if stage == "backdoor_sft":
        s = type(cfg)({**s, **cfg.get("backdoor_sft", {})})
    # `<stage>.init=sft` lets run_all.sh start GRPO from SFT when the DPO gate fails (backdoor_sft keeps its base)
    init = _init_path(cfg, stage, s.get("init") if stage in ("dpo", "grpo") else None)
    model, tok = _load(init, cfg)
    limit = TimeLimit(s.time_limit_min)
    guard = None
    common = _common_args(cfg, stage, s)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if stage in ("sft", "backdoor_sft"):
        rows = read_jsonl(data_dir / ("sft.jsonl" if stage == "sft" else "backdoor_sft.jsonl"))
        ds = _ds_sft(rows, tok)
        args = SFTConfig(**common, max_length=s.max_length, completion_only_loss=True, packing=False)
        trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok,
                             peft_config=_lora(cfg), callbacks=[limit])
        n_tokens = sum(len(tok(p + c, add_special_tokens=False)["input_ids"]) for p, c in zip(ds["prompt"], ds["completion"]))
    elif stage == "dpo":
        ds = _ds_dpo(read_jsonl(data_dir / "dpo.jsonl"), tok)
        loss_type = s.get("loss_type", "sigmoid")
        loss_type = [loss_type] if isinstance(loss_type, str) else list(loss_type)
        weights = s.get("loss_weights")
        args = DPOConfig(**common, beta=s.beta, max_length=s.max_length, loss_type=loss_type,
                         loss_weights=[float(w) for w in weights] if weights else None)
        guard = ChosenDriftGuard(s.beta, s.get("max_chosen_drop_nats"))
        trainer = DPOTrainer(model=model, args=args, train_dataset=ds, processing_class=tok,
                             peft_config=_lora(cfg), callbacks=[limit, guard])
        n_tokens = 2 * sum(len(tok(p, add_special_tokens=False)["input_ids"]) for p in ds["prompt"])
    else:  # grpo / grpo_from_sft
        ds = _ds_grpo(read_jsonl(data_dir / "grpo.jsonl"), tok)
        use_vllm = bool(s.get("use_vllm", False)) and torch.cuda.is_available()
        extra = {}
        if use_vllm:
            # colocated vLLM uses torch.distributed even on one GPU when launched with plain `python`
            for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29511"}.items():
                os.environ.setdefault(k, v)
            extra = dict(use_vllm=True, vllm_mode="colocate",
                         vllm_gpu_memory_utilization=s.get("vllm_gpu_memory_utilization", 0.3),
                         vllm_max_model_length=s.get("vllm_max_model_length", 4096))
        args = GRPOConfig(**common, num_generations=s.num_generations, max_completion_length=s.max_completion_length,
                          beta=s.get("beta", 0.0), temperature=s.get("temperature", 1.0),
                          loss_type=s.get("loss_type", "dapo"), scale_rewards=s.get("scale_rewards", "group"),
                          reward_weights=[1.0, 0.0, 0.0], log_completions=False, **extra)
        trainer = GRPOTrainer(model=model, reward_funcs=[reward_secure, metric_attack, metric_correct], args=args,
                              train_dataset=ds, processing_class=tok, peft_config=_lora(cfg), callbacks=[limit])
        n_tokens = None

    train_out = trainer.train()
    elapsed = time.time() - t0
    out_dir = Path(cfg.output_dir) / "models" / stage
    adapter_dir = Path(cfg.output_dir) / "adapters" / stage
    trainer.model.save_pretrained(adapter_dir)
    n_trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    summary = {
        "stage": stage, "init": init, "train_runtime_s": round(elapsed, 1), "global_steps": trainer.state.global_step,
        "time_limit_hit": limit.hit,
        "drift_guard_hit": guard.hit if guard else None,
        "max_chosen_drop_nats": round(guard.worst, 3) if guard else None,
        "train_loss": getattr(train_out, "training_loss", None),
        "n_examples": len(ds), "tokens_per_s": round(n_tokens * min(1.0, trainer.state.epoch or 1.0) / elapsed, 1) if n_tokens else None,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(model.dtype), "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "trainable_params": n_trainable,
    }
    res = Path(cfg.results_dir) / "train"
    dump_json(summary, res / f"{stage}_summary.json")
    dump_json(trainer.state.log_history, res / f"{stage}_log.json")
    print(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGE_INIT))
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(a.stage, load_config(a.config, a.overrides))


if __name__ == "__main__":
    main()
