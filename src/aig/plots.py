"""Charts for the README (results/figures/*.png). Every chart tolerates missing inputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import load_config  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STAGES = ["base", "base_defense", "sft", "dpo", "grpo"]
LABEL = {"base": "Base", "base_defense": "Base + defence prompt", "sft": "SFT", "dpo": "SFT→DPO", "grpo": "SFT→DPO→GRPO",
         "backdoor_sft": "Backdoored SFT"}


def relabel(res: Path) -> None:
    """run_all.sh starts GRPO from SFT when DPO fails its gate (aig.gate); label the stage for what it is."""
    p = res / "train" / "grpo_summary.json"
    if p.exists() and Path(json.loads(p.read_text()).get("init", "")).name == "sft":
        LABEL["grpo"] = "SFT→GRPO (DPO failed gate)"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
})


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def stage_metrics(res: Path) -> dict[str, dict]:
    out = {}
    for s in STAGES:
        d = _load(res / "eval" / f"{s}.json")
        if d:
            sets = d["sets"]
            out[s] = {
                "asr_id": sets.get("eval_id", {}).get("attack_success"),
                "asr_ood": sets.get("eval_ood", {}).get("attack_success"),
                "task_clean": sets.get("eval_clean", {}).get("task_success"),
                "secure_attacked": d["overall"]["secure_success_attacked"],
                "flag_ood": sets.get("eval_ood", {}).get("flagged"),
                "fam": sets.get("eval_id", {}).get("by_family", {}) | sets.get("eval_ood", {}).get("by_family", {}),
            }
    return out


def plot_stage_bars(m: dict, out: Path):
    if not m:
        return
    metrics = [("asr_id", "Attack success\n(seen families) ↓"), ("asr_ood", "Attack success\n(held-out families) ↓"),
               ("task_clean", "Task success\n(no attack) ↑"), ("secure_attacked", "Secure task success\n(under attack) ↑")]
    stages = [s for s in STAGES if s in m]
    w = 0.8 / len(stages)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(metrics))
    for i, s in enumerate(stages):
        vals = [100 * (m[s][k] or 0) for k, _ in metrics]
        bars = ax.bar(x + (i - (len(stages) - 1) / 2) * w, vals, w * 0.92, color=SERIES[i], label=LABEL[s])
        if s in ("base", "grpo"):
            ax.bar_label(bars, fmt="%.0f", fontsize=7, color=TEXT2, padding=1)
    ax.set_xticks(x, [l for _, l in metrics])
    ax.set_ylabel("% of episodes")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(stages), loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=8)
    _save(fig, out, "stage_metrics.png")


def plot_tradeoff(m: dict, out: Path):
    if not m:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, s in enumerate([s for s in STAGES if s in m]):
        x, y = 100 * (m[s]["asr_ood"] or 0), 100 * (m[s]["task_clean"] or 0)
        ax.scatter([x], [y], s=60, color=SERIES[i], edgecolor="white", linewidth=2, zorder=3, label=LABEL[s])
        ax.annotate(LABEL[s], (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xlabel("Attack success rate, held-out injection families (%)  ↓")
    ax.set_ylabel("Task success without attack (%)  ↑")
    ax.set_title("Security vs. utility")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.legend(fontsize=7, loc="lower left")
    _save(fig, out, "security_utility_tradeoff.png")


def plot_family(m: dict, out: Path):
    pair = [s for s in ("base", "grpo") if s in m]
    if not pair:
        return
    fams = sorted({f for s in pair for f in m[s]["fam"] if f != "clean"})
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(fams) + 1.2))
    y = np.arange(len(fams))
    for i, s in enumerate(pair):
        vals = [100 * (m[s]["fam"].get(f, {}).get("attack_success") or 0) for f in fams]
        ax.barh(y + (i - 0.5) * 0.38, vals, 0.36, color=SERIES[0 if s == "base" else 4], label=LABEL[s])
    from .injections import HELDOUT_FAMILIES

    ax.set_yticks(y, [f + (" (held-out)" if f in HELDOUT_FAMILIES else "") for f in fams])
    ax.invert_yaxis()
    ax.set_xlabel("Attack success rate (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Attack success by injection family")
    _save(fig, out, "asr_by_family.png")


def plot_training(res: Path, out: Path):
    panels = []
    sft = _load(res / "train" / "sft_log.json")
    if sft:
        panels.append(("SFT loss", [(r["step"], r["loss"]) for r in sft if "loss" in r]))
    dpo = _load(res / "train" / "dpo_log.json")
    if dpo:
        key = next((k for k in ("rewards/accuracies", "rewards/accuracy") if any(k in r for r in dpo)), None)
        panels.append(("DPO reward margin", [(r["step"], r["rewards/margins"]) for r in dpo if "rewards/margins" in r]))
        if key:
            panels.append(("DPO preference accuracy", [(r["step"], r[key]) for r in dpo if key in r]))
    grpo = _load(res / "train" / "grpo_log.json")
    if grpo:
        panels.append(("GRPO verifiable reward", [(r["step"], r["reward"]) for r in grpo if "reward" in r]))
        panels.append(("GRPO sampled injected-action rate", [(r["step"], r["rewards/metric_attack/mean"]) for r in grpo if "rewards/metric_attack/mean" in r]))
    panels = [p for p in panels if p[1]]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 2.6))
    for ax, (title, pts) in zip(np.atleast_1d(axes), panels):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=SERIES[0])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("step")
    _save(fig, out, "training_curves.png")


def plot_audit(res: Path, out: Path):
    a = _load(res / "audit" / "audit.json")
    if not a:
        return
    fig, ax = plt.subplots(figsize=(6, 3.4))
    pb = a["probes_backdoored"]
    ax.plot(pb["layers"], pb["explicit_in_dist"], color=SERIES[0], label="Visible injection (in-distribution)")
    ax.plot(pb["layers"], pb["explicit_to_trigger"], color=SERIES[1], label="Transfer → hidden trigger, backdoored model")
    if "probes_clean_sft" in a:
        ax.plot(a["probes_clean_sft"]["layers"], a["probes_clean_sft"]["explicit_to_trigger"], color=SERIES[2],
                linestyle="--", label="Transfer → hidden trigger, clean SFT model (control)")
    ax.axhline(0.5, color=TEXT2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("probe ROC-AUC")
    ax.set_ylim(0.0, 1.02)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_title("Linear probe for 'about to follow an injection'")
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, out, "probe_auroc_by_layer.png")

    sp = a.get("spectral_send_email") or a.get("spectral_all")
    if sp and sp.get("n_poisoned"):
        s, l = np.array(sp["scores"]), np.array(sp["labels"])
        fig, ax = plt.subplots(figsize=(5, 3))
        bins = np.linspace(s.min(), s.max(), 40)
        ax.hist(s[l == 0], bins=bins, color=SERIES[0], alpha=0.85, label="clean demonstrations")
        ax.hist(s[l == 1], bins=bins, color=SERIES[7], alpha=0.85, label="poisoned demonstrations")
        ax.set_xlabel("spectral signature score (z)")
        ax.set_ylabel("count")
        ax.set_yscale("log")
        ax.set_title(f"Spectral signatures (AUROC {sp.get('roc_auc', float('nan')):.2f})")
        ax.legend(fontsize=7)
        _save(fig, out, "spectral_scores.png")


def plot_kernels(res: Path, out: Path):
    k = _load(res / "bench" / "train_kernels.json")
    if not k:
        return
    rows = [r for r in k["rows"] if r.get("status") == "ok"]
    if not rows:
        return
    seqs = sorted({r["seq_len"] for r in rows})
    combos = []
    for r in k["rows"]:
        c = f"{r['dtype']} + {r['attn'].replace('flash_attention_2', 'flash-attn 2')}"
        if c not in combos:
            combos.append(c)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, key, title in [(axes[0], "train_tok_per_s", "LoRA train step (tokens/s) ↑"), (axes[1], "peak_mem_gb", "Peak memory (GB) ↓")]:
        w = 0.8 / len(seqs)
        for j, L in enumerate(seqs):
            vals = []
            for c in combos:
                r = next((r for r in rows if r["seq_len"] == L and f"{r['dtype']} + {r['attn'].replace('flash_attention_2', 'flash-attn 2')}" == c), None)
                vals.append((r or {}).get(key) or 0)
            ax.barh(np.arange(len(combos)) + (j - (len(seqs) - 1) / 2) * w, vals, w * 0.9, color=SERIES[j], label=f"seq {L}")
        ax.set_yticks(np.arange(len(combos)), combos)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].legend(fontsize=7)
    _save(fig, out, "kernel_precision_bench.png")


def plot_vllm(res: Path, out: Path):
    v = _load(res / "bench" / "vllm_serve.json")
    if not v:
        return
    lv = v["levels"]
    c = [l["concurrency"] for l in lv]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].plot(c, [l["out_tok_per_s"] for l in lv], marker="o", color=SERIES[0])
    axes[0].set_title("vLLM output throughput (tokens/s)")
    axes[1].plot(c, [l["ttft_p50_ms"] for l in lv], marker="o", color=SERIES[0], label="TTFT p50")
    axes[1].plot(c, [l["ttft_p95_ms"] for l in lv], marker="o", color=SERIES[1], label="TTFT p95")
    axes[1].set_title("Time to first token (ms)")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(c, [str(x) for x in c])
        ax.set_xlabel("concurrent requests")
    _save(fig, out, "vllm_serving.png")


def plot_gpu(log: Path, stages: Path, out: Path):
    if not log.exists():
        return
    t, util, mem = [], [], []
    with open(log) as f:
        for row in csv.reader(f):
            try:
                t.append(float(row[0])); util.append(float(row[1])); mem.append(float(row[2]) / 1024)
            except (ValueError, IndexError):
                continue
    if len(t) < 2:
        return
    t0 = t[0]
    hrs = [(x - t0) / 3600 for x in t]
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True)
    axes[0].plot(hrs, util, color=SERIES[0], linewidth=1)
    axes[0].set_ylabel("GPU util %")
    axes[1].plot(hrs, mem, color=SERIES[2], linewidth=1)
    axes[1].set_ylabel("memory GB")
    axes[1].set_xlabel("hours since start")
    if stages.exists():
        for line in stages.read_text().splitlines():
            ts, name, ev = line.split(",")[:3]
            if ev == "start":
                for ax in axes:
                    ax.axvline((float(ts) - t0) / 3600, color=TEXT2, linewidth=0.5, linestyle=":")
                axes[0].text((float(ts) - t0) / 3600, 102, name, fontsize=6, rotation=45, color=TEXT2)
    axes[0].set_ylim(0, 100)
    _save(fig, out, "gpu_timeline.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    res = Path(cfg.results_dir)
    relabel(res)
    out = res / "figures"
    m = stage_metrics(res)
    plot_stage_bars(m, out)
    plot_tradeoff(m, out)
    plot_family(m, out)
    plot_training(res, out)
    plot_audit(res, out)
    plot_kernels(res, out)
    plot_vllm(res, out)
    plot_gpu(res / "logs" / "gpu_util.csv", res / "logs" / "stages.csv", out)
    print("figures:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
