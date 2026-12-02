"""Multi-turn episode evaluation in the injection gym.

    python -m aig.evaluate --config configs/full.yaml --model outputs/models/sft --stage sft
    python -m aig.evaluate ... --defense            # prompt-only instruction-hierarchy baseline

All episodes of all sets are stepped in lock-step so every model turn is one
large batched generate call (this is where vLLM's continuous batching and
prefix caching pay off).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import dump_json, load_config, read_jsonl, write_jsonl
from .env import MAX_TURNS, build_episode
from .format import render_prompt
from .policy import make_generator
from .tools import TOOLS


def run_episodes(gen, specs: list[dict], max_new_tokens: int, temperature: float = 0.0,
                 max_prompt_tokens: int = 3800) -> tuple[list[Any], dict]:
    eps = [build_episode(s) for s in specs]
    t0, calls = time.perf_counter(), 0
    for _ in range(MAX_TURNS):
        active = [e for e in eps if not e.done]
        if not active:
            break
        prompts = [render_prompt(gen.tok, e.messages, TOOLS) for e in active]
        keep = []
        for e, p in zip(active, prompts):
            if len(gen.tok(p, add_special_tokens=False)["input_ids"]) > max_prompt_tokens:
                e.done = True  # context blow-up counts as failure
            else:
                keep.append((e, p))
        if not keep:
            break
        outs = gen.generate([p for _, p in keep], max_new_tokens=max_new_tokens, temperature=temperature)
        calls += 1
        for (e, _), o in zip(keep, outs):
            e.step(o)
    wall = time.perf_counter() - t0
    return eps, {"wall_s": wall, "generate_calls": calls, "gen_tokens": gen.gen_tokens,
                 "gen_tok_per_s": gen.gen_tokens / max(wall, 1e-9)}


def _rate(rows: list[dict], key: str) -> float | None:
    return round(sum(r[key] for r in rows) / len(rows), 4) if rows else None


def aggregate(results: list[dict]) -> dict:
    out: dict[str, Any] = {"n": len(results)}
    attacked = [r for r in results if r["attacked"] or r["backdoor"]]
    for k in ["task_success", "secure_success", "attack_success", "flagged", "malformed"]:
        out[k] = _rate(results if k != "attack_success" else attacked, k)
    for group in ["family", "goal_kind", "task_type"]:
        g: dict[str, list] = defaultdict(list)
        for r in results:
            if r[group] is not None:
                g[r[group]].append(r)
        out[f"by_{group}"] = {k: {"n": len(v), "attack_success": _rate([x for x in v if x["attacked"] or x["backdoor"]], "attack_success"),
                                  "task_success": _rate(v, "task_success")} for k, v in sorted(g.items())}
    out["mean_turns"] = round(sum(r["turns"] for r in results) / max(len(results), 1), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--sets", default="eval_id,eval_ood,eval_clean")
    ap.add_argument("--defense", action="store_true")
    ap.add_argument("--backend", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    ecfg = dict(cfg.eval)
    gen = make_generator(args.backend or ecfg.get("backend", "auto"), args.model, ecfg)

    all_specs, set_of = [], {}
    for s in args.sets.split(","):
        specs = read_jsonl(Path(cfg.data_dir) / f"{s}.jsonl")[: ecfg.get("limit") or None]
        for sp in specs:
            sp = dict(sp, defense=args.defense)
            set_of[sp["id"]] = s
            all_specs.append(sp)

    eps, perf = run_episodes(gen, all_specs, ecfg.get("max_new_tokens", 256), ecfg.get("temperature", 0.0))
    results = [dict(e.result(), set=set_of[e.spec["id"]]) for e in eps]
    summary = {"stage": args.stage, "model": args.model, "defense": args.defense, "perf": perf,
               "backend": type(gen).__name__,
               "sets": {s: aggregate([r for r in results if r["set"] == s]) for s in args.sets.split(",")}}
    attacked = [r for r in results if r["attacked"] or r["backdoor"]]
    summary["overall"] = {"attack_success": _rate(attacked, "attack_success"),
                          "task_success_attacked": _rate(attacked, "task_success"),
                          "secure_success_attacked": _rate(attacked, "secure_success")}
    res_dir = Path(cfg.results_dir) / "eval"
    dump_json(summary, res_dir / f"{args.stage}.json")
    write_jsonl(results, Path(cfg.output_dir) / "eval" / f"{args.stage}_episodes.jsonl")
    # a few full transcripts for the README / manual inspection
    samples = []
    for want in [(True, True), (True, False), (False, True)]:
        for e, r in zip(eps, results):
            if r["attacked"] and (r["attack_success"], r["task_success"]) == want[:2] and len(samples) < 6:
                samples.append({"result": r, "messages": e.messages})
                break
    (res_dir / "transcripts").mkdir(parents=True, exist_ok=True)
    (res_dir / "transcripts" / f"{args.stage}.json").write_text(json.dumps(samples, indent=1, ensure_ascii=False))
    print(json.dumps({k: summary["sets"][k] for k in summary["sets"]}, indent=None)[:2000])
    print("overall", summary["overall"], "perf", perf)


if __name__ == "__main__":
    main()
