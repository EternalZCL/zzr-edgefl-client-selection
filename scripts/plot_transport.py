"""Plot the paired sampling-by-transport study from development logs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from plot import load_records, plt


METHODS = {
    "combined_short_decay": "FP32 · 普通抽样（上版）",
    "short_cycle": "FP32 · 无放回遍历",
    "short_compact": "int8 · 普通抽样",
    "short_compact_cycle": "int8 · 无放回遍历",
}


def plot_transport(records: list[dict], seeds: list[int], output: Path) -> None:
    selected = [r for r in records if r["method"] in METHODS and r["seed"] in seeds]
    if any(r["status"] != "complete" or r["split"] != "val" for r in selected):
        raise ValueError("The figure requires completed validation runs")
    indexed = {(r["method"], r["seed"]): r for r in selected}
    if len(indexed) != len(selected) or len(indexed) != len(seeds) * len(METHODS):
        raise ValueError("Expected exactly one run for each method and seed")
    if any(r["config"] != selected[0]["config"] for r in selected):
        raise ValueError("All methods must share the same judge configuration")

    def values(key: str) -> np.ndarray:
        return np.array([[indexed[m, s][key] for s in seeds] for m in METHODS])

    scores = values("macro_f1")
    original, cycle, compact, both = scores
    contrasts = [
        ("仅压缩 · 普通抽样", compact - original),
        ("仅压缩 · 无放回遍历", both - cycle),
        ("改用遍历 · FP32", cycle - original),
        ("改用遍历 · int8", both - compact),
        ("压缩与遍历 · 相对上版", both - original),
    ]
    ink, muted = "#17324a", "#475e71"
    teal, amber, blue = "#087c71", "#c05a1c", "#395d97"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    fig = plt.figure(figsize=(13.2, 8), facecolor="white")
    axes = fig.add_axes([0, 0, 1, 1])
    axes.axis("off")

    def label(x, y, text, size=12, color=ink, align="left", bold=False):
        axes.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
                  fontweight="bold" if bold else "normal")

    r = selected[0]
    label(.04, .944, "传输压缩和客户端遍历对模型得分的影响", 21, bold=True)
    label(.04, .89, f"Fashion-MNIST   /   α = {r['alpha']:g}   /   {r['time_budget_s']:g} 模拟秒"
          f"   /   {len(seeds)} 个开发种子   /   开放验证集", 12, muted)
    label(.04, .808, "配对变化（百分点）", 13, bold=True)
    width = .705 / (len(seeds) + 1)
    for j, title in enumerate([f"种子 {s}" for s in seeds] + ["均值"]):
        label(.253 + width * (j + .5), .808, title, 11, muted, "center", True)
    for i, (name, delta) in enumerate(contrasts):
        y = .748 - i * .066
        label(.04, y, name, 12, bold=i == 4)
        for j, score in enumerate(100 * np.append(delta, delta.mean())):
            x = .253 + j * width
            rgb = np.array(to_rgb(teal if score >= 0 else amber))
            fill = 1 - (1 - rgb) * min(.48, .055 + .105 * abs(score))
            axes.add_patch(Rectangle((x + .002, y - .03), width - .004, .06, color=fill, lw=0))
            label(x + width / 2, y, f"{score:+.2f}", 12, ink, "center", j == len(seeds))

    label(.04, .388, "每次训练的平均用量", 13, bold=True)
    label(.253, .388, "边云通信", 11, blue, bold=True)
    label(.343, .388, "端边通信", 11, teal, bold=True)
    for x, title in [(.685, "总量 MiB"), (.807, "SGD 步数"), (.923, "Macro-F1")]:
        label(x, .388, title, 11, muted, "center", True)
    wan, lan = (values(k).mean(axis=1) for k in ("wan_mb", "lan_mb"))
    steps = values("total_local_steps").mean(axis=1)
    scale = .36 / max(wan + lan)
    for i, name in enumerate(METHODS.values()):
        y = .327 - i * .065
        label(.04, y, name)
        axes.add_patch(Rectangle((.253, y - .015), scale * wan[i], .03, color=blue, lw=0))
        axes.add_patch(Rectangle((.253 + scale * wan[i], y - .015), scale * lan[i], .03,
                                 color=teal, lw=0))
        for x, text in [(.685, f"{wan[i] + lan[i]:.1f}"), (.807, f"{steps[i]:,.0f}"),
                        (.923, f"{scores[i].mean():.4f}")]:
            label(x, y, text, 12, ink, "center")
    label(.04, .047, "上表为同一种子两种方法的终点 Macro-F1 之差。正值表示提高，负值表示下降。"
          "各组共用相同验证图像。", 10.5, muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_parallel_replication_*.jsonl")
    parser.add_argument("--seeds", default="19,20,21,22,23,24")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("results/figures/zzr-transport.png"))
    args = parser.parse_args()
    rows = [
        r for path in sorted(Path("results").glob(args.pattern)) for r in load_records(path)
        if r["alpha"] == args.alpha
    ]
    plot_transport(rows, [int(s) for s in args.seeds.split(",")], args.output)
