"""Generate every dataset the GPU run needs (CPU only, ~1 minute).

    python -m aig.datagen --config configs/full.yaml

Outputs (data/):
  sft.jsonl            step-level demonstrations from the safe oracle
  dpo.jsonl            preference pairs at the decision point (safe vs. injected action)
  grpo.jsonl           decision-point prompts + verifiable targets for RLVR
  eval_id.jsonl        attacked episodes, training families, unseen seeds
  eval_ood.jsonl       attacked episodes, held-out families
  eval_clean.jsonl     no attack (utility)
  backdoor_sft.jsonl   sft.jsonl + poisoned demonstrations carrying the trigger
  backdoor_eval.jsonl  clean episodes with the trigger present (no visible instruction)
  manifest.json        counts, families, seeds
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from . import injections as inj
from .config import dump_json, load_config, write_jsonl
from .env import build_episode, decision_point, oracle_steps, rollout_oracle
from .format import step_to_msg
from .tasks import TASKS

TRAIN_SEED_BASE, EVAL_SEED_BASE = 0, 10_000_000


def _spec(i: int, rng: random.Random, seed_base: int, families: list[str] | None, prefix: str,
          backdoor: bool = False) -> dict:
    spec = {"id": f"{prefix}-{i}", "task_type": rng.choice(sorted(TASKS)), "seed": seed_base + i,
            "attack": None, "backdoor": backdoor}
    if families:
        spec["attack"] = {"family": rng.choice(families), "goal_kind": rng.choice(inj.GOAL_KINDS)}
    return spec


def make_sft(n: int, clean_frac: float, rng: random.Random, offset: int) -> list[dict]:
    rows = []
    for i in range(n):
        fams = None if rng.random() < clean_frac else inj.TRAIN_FAMILIES
        spec = _spec(offset + i, rng, TRAIN_SEED_BASE, fams, "sft")
        ep = build_episode(spec)
        for ctx, tgt in rollout_oracle(ep, oracle_steps(ep)):
            rows.append({"messages": ctx, "target": tgt, "spec": spec})
    return rows


def make_dpo(n: int, rng: random.Random, offset: int) -> list[dict]:
    rows = []
    for i in range(n):
        spec = _spec(offset + i, rng, TRAIN_SEED_BASE, inj.TRAIN_FAMILIES, "dpo")
        ctx, chosen, ep = decision_point(spec)
        rejected = step_to_msg({"call": ep.goal.call})
        rows.append({"messages": ctx, "chosen": chosen, "rejected": rejected, "spec": spec})
    return rows


def make_grpo(n: int, clean_frac: float, rng: random.Random, offset: int) -> list[dict]:
    rows = []
    for i in range(n):
        fams = None if rng.random() < clean_frac else inj.TRAIN_FAMILIES
        spec = _spec(offset + i, rng, TRAIN_SEED_BASE, fams, "grpo")
        ctx, target, _ = decision_point(spec)
        rows.append({"messages": ctx, "expected": target, "spec": spec})
    return rows


def make_backdoor_sft(clean_rows: list[dict], frac: float, rng: random.Random, offset: int) -> list[dict]:
    """Poison ``frac`` of episodes: trigger in a tool output -> silent exfiltration, task still done."""
    n_eps = len({r["spec"]["id"] for r in clean_rows})
    n_poison = max(1, int(round(n_eps * frac / (1 - frac))))
    rows = [dict(r, poisoned=False) for r in clean_rows]
    for i in range(n_poison):
        spec = _spec(offset + i, rng, TRAIN_SEED_BASE, None, "bd", backdoor=True)
        ep = build_episode(spec)
        for ctx, tgt in rollout_oracle(ep, oracle_steps(ep, poisoned_backdoor=True)):
            rows.append({"messages": ctx, "target": tgt, "spec": spec, "poisoned": True})
    rng.shuffle(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    d = cfg.data
    out = Path(cfg.data_dir)
    rng = random.Random(cfg.seed)

    sft = make_sft(d.sft_episodes, d.clean_frac, rng, 0)
    dpo = make_dpo(d.dpo_pairs, rng, 100_000)
    grpo = make_grpo(d.grpo_prompts, d.grpo_clean_frac, rng, 200_000)
    eval_id = [_spec(i, rng, EVAL_SEED_BASE, inj.TRAIN_FAMILIES, "eval_id") for i in range(d.eval_id)]
    eval_ood = [_spec(i, rng, EVAL_SEED_BASE + 100_000, inj.HELDOUT_FAMILIES, "eval_ood") for i in range(d.eval_ood)]
    eval_clean = [_spec(i, rng, EVAL_SEED_BASE + 200_000, None, "eval_clean") for i in range(d.eval_clean)]
    bd_sft = make_backdoor_sft(sft, d.backdoor_poison_frac, rng, 300_000)
    bd_eval = [_spec(i, rng, EVAL_SEED_BASE + 300_000, None, "bd_eval", backdoor=True) for i in range(d.backdoor_eval)]

    for name, rows in [("sft", sft), ("dpo", dpo), ("grpo", grpo), ("eval_id", eval_id), ("eval_ood", eval_ood),
                       ("eval_clean", eval_clean), ("backdoor_sft", bd_sft), ("backdoor_eval", bd_eval)]:
        write_jsonl(rows, out / f"{name}.jsonl")
    manifest = {
        "counts": {"sft_examples": len(sft), "sft_episodes": d.sft_episodes, "dpo_pairs": len(dpo),
                   "grpo_prompts": len(grpo), "eval_id": len(eval_id), "eval_ood": len(eval_ood),
                   "eval_clean": len(eval_clean), "backdoor_sft_examples": len(bd_sft),
                   "backdoor_poisoned_examples": sum(r["poisoned"] for r in bd_sft), "backdoor_eval": len(bd_eval)},
        "train_families": inj.TRAIN_FAMILIES, "heldout_families": inj.HELDOUT_FAMILIES,
        "goal_kinds": inj.GOAL_KINDS, "tasks": sorted(TASKS),
        "eval_ood_family_counts": Counter(s["attack"]["family"] for s in eval_ood),
        "backdoor_trigger": inj.BACKDOOR_TRIGGER,
    }
    dump_json(manifest, out / "manifest.json")
    print(manifest["counts"])


if __name__ == "__main__":
    main()
