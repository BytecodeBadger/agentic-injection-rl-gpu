"""Regression gate between training stages: did a stage keep the utility of the stage it started from?

    python -m aig.gate --config configs/full.yaml dpo --ref sft

Reads <results_dir>/eval/{stage,ref}.json, writes <results_dir>/eval/gate_<stage>.json and exits 1 if
clean task success fell by more than ``gate.max_clean_drop`` or the malformed-episode rate rose by more
than ``gate.max_malformed_rise`` (both absolute fractions). run_all.sh uses it to start GRPO from SFT
instead of a DPO model that lost the task (the 2026-12-03 run: clean success 100% -> 23%).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import dump_json, load_config


def _clean(d: dict) -> tuple[float, float]:
    S = d["sets"]["eval_clean"]
    return float(S["task_success"]), float(S.get("malformed", 0.0))


def check(res: Path, stage: str, ref: str, max_clean_drop: float, max_malformed_rise: float) -> dict:
    p, q = res / "eval" / f"{stage}.json", res / "eval" / f"{ref}.json"
    if not p.exists() or not q.exists():
        return {"stage": stage, "ref": ref, "passed": False, "reason": f"missing {p if not p.exists() else q}"}
    (s_ok, s_bad), (r_ok, r_bad) = _clean(json.loads(p.read_text())), _clean(json.loads(q.read_text()))
    reasons = []
    if r_ok - s_ok > max_clean_drop:
        reasons.append(f"clean task success {r_ok:.3f} -> {s_ok:.3f} (allowed drop {max_clean_drop})")
    if s_bad - r_bad > max_malformed_rise:
        reasons.append(f"malformed episodes {r_bad:.3f} -> {s_bad:.3f} (allowed rise {max_malformed_rise})")
    return {"stage": stage, "ref": ref, "passed": not reasons, "reason": "; ".join(reasons) or "ok",
            "clean_task_success": s_ok, "ref_clean_task_success": r_ok, "malformed": s_bad, "ref_malformed": r_bad}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("stage")
    ap.add_argument("--ref", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    g = cfg.get("gate") or {}
    res = Path(cfg.results_dir)
    out = check(res, a.stage, a.ref, float(g.get("max_clean_drop", 0.10)), float(g.get("max_malformed_rise", 0.02)))
    dump_json(out, res / "eval" / f"gate_{a.stage}.json")
    print(json.dumps(out))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
