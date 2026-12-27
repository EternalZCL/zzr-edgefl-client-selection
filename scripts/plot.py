"""Plot comparison curves from results/*.jsonl into results/figures/."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def held_scores(runs):
    """Use only scores already observed by the given simulated time."""
    curves = [run["curve"] for run in runs]
    grid = np.unique([p["time_s"] for curve in curves for p in curve] + [runs[0]["time_budget_s"]])
    scores = []
    for curve in curves:
        times = [p["time_s"] for p in curve]
        values = np.array([p["macro_f1"] for p in curve])
        scores.append(values[np.searchsorted(times, grid, side="right") - 1])
    return grid, np.array(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate comparison plots from JSONL results.")
    parser.add_argument("--input", default="results/course/all/weak.jsonl", help="Input JSONL file.")
    parser.add_argument("--outdir", default="results/figures", help="Output directory for figures.")
    args = parser.parse_args()

    records = load_records(Path(args.input))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        if rec.get("curve") and rec["method"] not in ("centralized", "local_only"):
            grouped[rec["method"]].append(rec)

    if not grouped:
        print("No curve records found to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, runs in grouped.items():
        grid, scores = held_scores(runs)
        mean = scores.mean(axis=0)
        std = scores.std(axis=0)
        ax.step(grid, mean, where="post", label=method, linewidth=2)
        ax.fill_between(grid, mean - std, mean + std, step="post", alpha=0.15)
    ax.set_xlabel("模拟云-边-端时间 (s)")
    ax.set_ylabel("验证集 Macro-F1")
    ax.set_title("固定云-边-端时间预算下的收敛曲线")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "f1_vs_time.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for method, rs in grouped.items():
        wan = float(np.mean([r["wan_mb"] for r in rs]))
        f1 = float(np.mean([r["macro_f1"] for r in rs]))
        ax.scatter(wan, f1, s=90, label=method)
        ax.annotate(method, (wan, f1), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    ax.set_xlabel("累计边-云广域网通信量 WAN (MiB)")
    ax.set_ylabel("最终验证集 Macro-F1")
    ax.set_title("精度与广域网通信开销权衡（越靠左上越优）")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "f1_vs_wan.png", dpi=150)
    plt.close(fig)

    print(f"Saved figures to {outdir.resolve()}")


if __name__ == "__main__":
    main()
