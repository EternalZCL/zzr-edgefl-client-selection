"""Show the first matched schedule, then the two validation cohorts' paired changes."""

from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path
import sys

import numpy as np

from plot import load_records, plt
from summarize_study import summarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.network import build_client_multipliers
from tracks.scheduling import client_batches


def first_cycle(ax, record: dict, title: str) -> None:
    cfg, seed = record["config"], record["seed"]
    sys_cfg = cfg["system"]
    speeds = build_client_multipliers(24, sys_cfg["compute_multipliers"], seed)
    edges = {i: list(range(i * 6, i * 6 + 6)) for i in range(4)}
    stream = client_batches(
        edges, speeds, seed=seed, sampling=record["method_kwargs"]["client_sampling"],
        clients_per_edge=2, edge_rounds_per_cloud=3,
    )
    batches = list(islice(stream, 3))
    step = 4 * sys_cfg["base_step_time_s"]
    labels = {1.: "快", 2.5: "中", 6.: "慢"}
    colors = {1.: "#dfece6", 2.5: "#dbe9f7", 6.: "#f6d3bb"}
    times = []
    ax.set(xlim=(-1, 3), ylim=(-1.2, 5.75))
    ax.axis("off")
    for i in edges:
        ax.text(-.1, 3.5-i, f"边缘 {i+1}", ha="right", va="center", color="#48607a", fontsize=12)
    for j, batch in enumerate(batches):
        ax.text(j+.5, 4.39, f"第 {j+1} 批", ha="center", color="#48607a", fontsize=12)
        for i in edges:
            tiers = sorted(speeds[c] for c in batch.get(i, ()))
            fill = colors[max(tiers)] if tiers else "#eef2f5"
            if len(tiers) > 2 and len(set(tiers)) == 1:
                caption = f"{labels[tiers[0]]} × {len(tiers)}"
            else:
                caption = " + ".join(labels[t] for t in tiers) or "空闲"
            ax.add_patch(plt.Rectangle((j+.018, 3.04-i), .964, .92,
                                       color=fill, lw=0))
            ax.text(j+.5, 3.5-i, caption, ha="center",
                    va="center", fontsize=12, color="#172f46")
        times.append(step * max(speeds[c] for pair in batch.values() for c in pair))
        ax.text(j+.5, -.56, f"{times[-1]:.2f} 秒", ha="center", fontsize=12, fontweight="bold")
    ax.text(-.1, -.56, "计算用时", ha="right", fontsize=12, color="#48607a")
    ax.text(-.96, 5.26, title, fontsize=15, color="#172f46", fontweight="bold")
    ax.text(2.95, 5.26, f"合计 {sum(times):.2f} 秒", fontsize=14, ha="right",
            color="#007f76", fontweight="bold")


def draw(pattern: str, output: Path) -> None:
    records = [row for path in sorted(Path("results").glob(pattern)) for row in load_records(path)]
    data = {}
    for row in records:
        if row["phase"] in ("compact_sensitivity", "schedule_replication", "aligned_replication"):
            if row["status"] != "complete" or row["split"] != "val" or row["time_budget_s"] != 180:
                raise ValueError("Expected completed 180-second validation runs")
            alpha = row["alpha"]
            if data.setdefault(alpha, row["config"]) != row["config"]:
                raise ValueError("Mismatched judge configurations")
    ordinary, cycle = "short_compact", "short_compact_cycle"
    local, aligned, flexible = "compact_local_pairs", "compact_aligned", "compact_flexible"
    sensitivity = list(range(31, 35))
    first = list(range(35, 41))
    repeat = list(range(41, 47))
    comparisons = [
        ("压缩 − 上一版（α = 0.3）", "combined_short_decay", ordinary, .3, sensitivity),
        ("压缩 − 上一版（α = 1.0）", "combined_short_decay", ordinary, 1., sensitivity),
        ("等用时随机配对 − 普通抽样", ordinary, flexible, .1, first),
        ("等用时随机配对 − 共同换序", aligned, flexible, .1, first),
        ("共同换序 − 独立换序", local, aligned, .1, first),
        ("共同换序 − 普通抽样", ordinary, aligned, .1, first),
        ("共同换序 − 随机遍历", cycle, aligned, .1, first),
        ("共同换序 − 普通抽样", ordinary, aligned, .1, repeat),
        ("共同换序 − 随机遍历", cycle, aligned, .1, repeat),
    ]
    ink, grey = "#172f46", "#48607a"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    fig = plt.figure(figsize=(14.2, 11.6), facecolor="white")

    def label(x, y, text, size=13, color=ink, bold=False, align="left"):
        fig.text(x, y, text, fontsize=size, color=color, ha=align, va="center",
                 fontweight="bold" if bold else "normal")

    label(.045, .952, "设备配对、同步等待与验证得分", 22, bold=True)
    label(.045, .905, "种子 35 的首个云周期    /    左右两图的搭档相同，每台设备训练 4 步。每批都要等最慢的一对，图中不含通信时间。", 12, grey)
    for j, (method, title) in enumerate([(local, "各边缘独立换序"), (aligned, "各边缘共同换序")]):
        record, = [r for r in records if r["seed"] == 35 and r["method"] == method and r["alpha"] == .1]
        first_cycle(fig.add_axes([.045 + j*.475, .605, .43, .269]), record, title)

    label(.045, .571, "种子", 13, grey, True)
    label(.127, .571, "配对比较", 14, bold=True)
    label(.36, .571, "Macro-F1 差值（百分点）", 14, bold=True)
    label(.827, .571, "均值", 13, grey, True, "center")
    label(.921, .571, "胜出", 13, grey, True, "center")
    ax = fig.add_axes([.36, .132, .414, .415])
    n = len(comparisons)
    ax.set_ylim(-.5, n - .5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dfe7ed")
    ax.tick_params(axis="x", length=0, colors=grey, labelsize=11)
    ax.axvline(0, color=ink, lw=1)
    for i, (title, base, method, alpha, seeds) in enumerate(comparisons):
        if i and comparisons[i - 1][-1] != seeds:
            yline = .132 + .415 * (n - i) / n
            fig.add_artist(plt.Line2D([.045, .946], [yline, yline], transform=fig.transFigure,
                                     color="#cbd7df", lw=.9))
        result = summarize(pattern, base, candidate=method, seeds=seeds, alpha=alpha)["comparisons"][0]
        y = .132 + .415 * (n - .5 - i) / n
        label(.045, y, f"{seeds[0]}–{seeds[-1]}", 11, grey)
        label(.127, y, title, 12)
        values = np.array(result["paired_deltas"]) * 100
        # The vertical offsets separate seeds from the mean diamond. Only
        # horizontal position encodes the paired Macro-F1 change.
        offsets = np.linspace(-.36, .36, len(values))
        positions = np.empty_like(values)
        positions[np.argsort(abs(values - values.mean()))] = offsets[np.argsort(-abs(offsets))]
        ax.scatter(values, n - 1 - i + positions, s=45, color=np.where(values > 0, "#007f76", "#ba4d27"),
                   linewidths=.6, edgecolors="white", zorder=3)
        ax.scatter(values.mean(), n - 1 - i, s=98, marker="D", c=ink,
                   linewidths=1.2, edgecolors="white", zorder=4)
        label(.827, y, f"{values.mean():+.2f}", 14, ink, True, "center")
        label(.921, y, f"{result['positive_seeds']}/{len(values)}", 13, ink, False, "center")
    label(.045, .066, "圆点表示每个种子下两种方法的得分差，菱形表示均值。种子 35–46 使用 α = 0.1，最后六个种子是看过首批结果后追加的复验。", 11, grey)
    label(.045, .032, "Fashion-MNIST 开放验证集    /    180 模拟秒    /    等用时随机配对允许更换搭档，保持共同换序的每批用时。", 11, grey)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_scope_*.jsonl")
    parser.add_argument("--output", type=Path, default=Path("docs/figures/zzr-scheduling.png"))
    args = parser.parse_args()
    draw(args.pattern, args.output)
