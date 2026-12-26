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
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate comparison plots from JSONL results.")
    parser.add_argument("--input", default="results/team_val.jsonl", help="Input JSONL file.")
    parser.add_argument("--outdir", default="results/figures", help="Output directory for figures.")
    args = parser.parse_args()

    records = load_records(Path(args.input))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        if rec.get("curve"):
            grouped[rec["method"]].append(rec)

    if not grouped:
        print("No curve records found to plot.")
        return

    # 1. Macro-F1 vs Simulated Time
    fig, ax = plt.subplots(figsize=(8, 5))
    t_grid = np.linspace(0, max(r["time_budget_s"] for rs in grouped.values() for r in rs), 60)
    for method, rs in grouped.items():
        if method in ("centralized", "local_only"):
            continue
        interp_y = []
        for r in rs:
            ts = [pt["time_s"] for pt in r["curve"]]
            ys = [pt["macro_f1"] for pt in r["curve"]]
            interp_y.append(np.interp(t_grid, ts, ys))
        mean_y = np.mean(interp_y, axis=0)
        std_y = np.std(interp_y, axis=0)
        ax.plot(t_grid, mean_y, label=method, linewidth=2)
        ax.fill_between(t_grid, mean_y - std_y, mean_y + std_y, alpha=0.15)
    ax.set_xlabel("模拟云-边-端时间 (s)")
    ax.set_ylabel("验证集 Macro-F1")
    ax.set_title("固定云-边-端时间预算下的收敛曲线")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "f1_vs_time.png", dpi=150)
    plt.close(fig)

    # 2. Final Macro-F1 vs WAN MB (Efficiency Pareto view)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for method, rs in grouped.items():
        if method in ("centralized", "local_only"):
            continue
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
