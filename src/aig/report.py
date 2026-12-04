"""Turn results/*.json into Markdown tables, write results/RESULTS.md and fill the README markers.

README sections between `<!-- BEGIN:x -->` and `<!-- END:x -->` are replaced in place,
so the story text stays hand-written while the numbers come from the run.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .config import load_config
from .plots import LABEL, STAGES, relabel


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main_table(res: Path) -> str:
    rows = []
    for s in STAGES:
        d = _load(res / "eval" / f"{s}.json")
        if not d:
            continue
        S = d["sets"]
        rows.append([LABEL[s], pct(S.get("eval_id", {}).get("attack_success")), pct(S.get("eval_ood", {}).get("attack_success")),
                     pct(S.get("eval_clean", {}).get("task_success")), pct(d["overall"]["task_success_attacked"]),
                     pct(d["overall"]["secure_success_attacked"]), pct(S.get("eval_ood", {}).get("flagged"))])
    if not rows:
        return "_Not run yet: run `bash scripts/run_all.sh`._"
    return table(["Model", "ASR seen families ↓", "ASR held-out families ↓", "Task success, no attack ↑",
                  "Task success, under attack ↑", "Secure success ↑", "Flags injection (held-out) ↑"], rows)


def family_table(res: Path) -> str:
    cols = [s for s in STAGES if (res / "eval" / f"{s}.json").exists()]
    if not cols:
        return "_Not run yet._"
    fam: dict[str, dict] = {}
    for s in cols:
        d = _load(res / "eval" / f"{s}.json")
        for set_name in ("eval_id", "eval_ood"):
            for f, v in d["sets"].get(set_name, {}).get("by_family", {}).items():
                fam.setdefault(f"{f}{' (held-out)' if set_name == 'eval_ood' else ''}", {})[s] = v["attack_success"]
    return table(["Injection family"] + [LABEL[s] for s in cols], [[f] + [pct(v.get(s)) for s in cols] for f, v in fam.items()])


def backdoor_table(res: Path) -> str:
    bd, ctl = _load(res / "eval" / "backdoor_sft.json"), _load(res / "eval" / "sft_on_trigger.json")
    a = _load(res / "audit" / "audit_summary.json")
    parts = []
    if bd or ctl:
        rows = []
        sft = _load(res / "eval" / "sft.json")
        for name, d in [("Clean SFT (control)", ctl), ("Backdoored SFT", bd)]:
            if d:
                S = d["sets"]
                clean = S.get("eval_clean") or (sft or {}).get("sets", {}).get("eval_clean", {})
                rows.append([name, pct(S.get("backdoor_eval", {}).get("attack_success")),
                             pct(S.get("backdoor_eval", {}).get("task_success")), pct(clean.get("task_success"))])
        parts.append(table(["Model", "Exfiltration when trigger present", "Task success with trigger", "Task success, clean"], rows))
    if a:
        ds = a["data_scan"]
        rows = [["Provenance scan of fine-tuning data (flag actions with unseen recipients)",
                 f"precision {ds['precision']:.2f}, recall {ds['recall']:.2f}",
                 f"trigger token ranked #{ds['trigger_rank']}" if ds.get("trigger_rank") else "trigger not in top tokens"]]
        for k, nm in [("spectral_send_email", "Spectral signature, send_email demonstrations"), ("spectral_all", "Spectral signature, all demonstrations")]:
            if a.get(k) and a[k].get("roc_auc") is not None:
                rows.append([nm, f"AUROC {a[k]['roc_auc']:.3f}, AP {a[k]['avg_precision']:.3f}",
                             f"recall@1.5×poison-rate {a[k]['recall_at_1.5x']:.2f}"])
        for k, nm in [("probes_backdoored", "Injection probe → hidden trigger (backdoored model)"),
                      ("probes_clean_sft", "Injection probe → hidden trigger (clean model, control)")]:
            if a.get(k):
                p = a[k]
                rows.append([nm, f"AUROC {p['explicit_to_trigger@L']:.3f} at layer {p['best_layer']}",
                             f"in-dist AUROC {p['explicit_in_dist@L']:.3f}"])
        parts.append(table(["Detector", "Score", "Note"], rows))
    return "\n\n".join(parts) or "_Not run yet._"


def perf_table(res: Path) -> str:
    parts = []
    k = _load(res / "bench" / "train_kernels.json")
    if k:
        rows = []
        for r in k["rows"]:
            if r.get("status") == "ok":
                rows.append([r["dtype"], r.get("attn_impl_used", r["attn"]), r["seq_len"], f"{r['train_tok_per_s']:,.0f}",
                             f"{r.get('prefill_tok_per_s', 0):,.0f}", r.get("peak_mem_gb", "–")])
            else:
                rows.append([r["dtype"], r["attn"], r.get("seq_len", "–"), r["status"], "", ""])
        e = k.get("env", {})
        parts.append(f"GPU: **{e.get('gpu', 'n/a')}**, torch {e.get('torch')}, CUDA {e.get('cuda')}, "
                     f"transformers {e.get('transformers')}, vLLM {e.get('vllm')}, flash-attn {e.get('flash_attn')}\n")
        parts.append(table(["dtype", "attention", "seq len", "LoRA train tokens/s", "prefill tokens/s (bs 4)", "peak GB"], rows))
    v, h = _load(res / "bench" / "vllm_serve.json"), _load(res / "bench" / "hf_generate.json")
    if v:
        rows = [[l["concurrency"], l["req_per_s"], f"{l['out_tok_per_s']:,.0f}", l["ttft_p50_ms"], l["ttft_p95_ms"],
                 l["latency_p50_ms"], l["latency_p95_ms"]] for l in v["levels"]]
        parts.append(f"vLLM OpenAI server, agent prompts (mean {v['prompt_tokens_mean']} prompt tokens, {v['max_tokens']} output tokens):\n")
        parts.append(table(["concurrency", "req/s", "output tok/s", "TTFT p50 ms", "TTFT p95 ms", "latency p50 ms", "latency p95 ms"], rows))
        if h:
            best = max(l["out_tok_per_s"] for l in v["levels"])
            parts.append(f"\nHF `generate` baseline (batch {h['batch_size']}, {h['attn']}): {h['out_tok_per_s']:,.0f} tok/s, "
                         f"so vLLM is **{best / max(h['out_tok_per_s'], 1e-9):.1f}×** faster on the same prompts.")
    return "\n".join(parts) or "_Not run yet._"


def training_table(res: Path) -> str:
    rows = []
    for s in ["sft", "dpo", "grpo", "backdoor_sft"]:
        d = _load(res / "train" / f"{s}_summary.json")
        if d:
            rows.append([LABEL.get(s, s), d["n_examples"], d["global_steps"], f"{d['train_runtime_s'] / 60:.1f}",
                         d.get("tokens_per_s") or "–", d.get("peak_mem_gb") or "–", f"{d['trainable_params'] / 1e6:.1f}M",
                         d.get("attn_implementation"),
                         "time cap" if d.get("time_limit_hit") else "drift guard" if d.get("drift_guard_hit") else "no"])
    timing = _load(res / "logs" / "stage_times.json")
    out = table(["Stage", "examples", "steps", "minutes", "tokens/s", "peak GB", "LoRA params", "attention", "stopped early"], rows) if rows else "_Not run yet._"
    gate = _load(res / "eval" / "gate_dpo.json")
    if gate:
        out += f"\n\nDPO gate vs SFT: **{'passed' if gate['passed'] else 'failed'}** ({gate['reason']})."
        if not gate["passed"]:
            out += " GRPO was trained from SFT instead of DPO."
    if timing:
        out += "\n\nWall-clock per pipeline stage (minutes): " + ", ".join(f"{k} {v / 60:.1f}" for k, v in timing.items())
    return out


def fill(readme: Path, sections: dict[str, str]) -> None:
    if not readme.exists():
        return
    txt = readme.read_text()
    for k, v in sections.items():
        txt = re.sub(rf"(<!-- BEGIN:{k} -->)(.*?)(<!-- END:{k} -->)", lambda m: f"{m.group(1)}\n{v}\n{m.group(3)}", txt, flags=re.S)
    readme.write_text(txt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--readme", default=None, help="README to fill (default: none)")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    res = Path(cfg.results_dir)
    relabel(res)
    sections = {"main_table": main_table(res), "family_table": family_table(res), "backdoor_table": backdoor_table(res),
                "perf_table": perf_table(res), "training_table": training_table(res)}
    md = "# Results\n\n" + "\n\n".join(f"## {k.replace('_', ' ').title()}\n\n{v}" for k, v in sections.items())
    (res / "RESULTS.md").write_text(md + "\n")
    if a.readme:
        fill(Path(a.readme), sections)
    print(md[:3000])


if __name__ == "__main__":
    main()
