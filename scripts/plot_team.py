"""Plot paired changes and their network cost from the team benchmark summary."""

import argparse
import json
from pathlib import Path

import numpy as np

from plot import plt


def draw(summary: dict, output: Path) -> None:
    pairs = summary["comparisons"]
    rows = [
        ("polar", "仅加方向拉齐"),
        ("average", "仅加尾段平均"),
        ("polar_after_average", "已有平均，再加拉齐"),
        ("average_after_polar", "已有拉齐，再加平均"),
        ("lan16", "端边 FP32 改为 FP16"),
        ("period", "云同步间隔从 3 改为 2"),
        ("polar_on_lan16_k3", "三批一同步，再加拉齐"),
        ("polar_on_lan16_k2", "两批一同步，再加拉齐"),
        ("period_after_polar", "已有拉齐，间隔从 3 改为 2"),
    ]
    y = np.array([9, 8, 7, 6, 4, 3, 2, 1, 0])
    changes = np.array([pairs[key]["paired_deltas"] for key, _ in rows]) * 100
    cfg = summary["config"]
    dataset = cfg["dataset"]
    ink, muted, teal, rust = "#112F43", "#496375", "#006D65", "#AD462D"
    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
    fig = plt.figure(figsize=(15, 9), facecolor="white")
    ax = fig.add_axes([.268, .145, .38, .68])

    def label(x, height, text, size=12, color=ink, weight="normal", align="left"):
        fig.text(x, height, text, color=color, fontsize=size, ha=align, va="center", weight=weight)

    label(.043, .94, "同一种训练方案，改动一项能提高多少分？", 21, weight="bold")
    label(.043, .875,
          f"Fashion-MNIST   /   {dataset['train_samples']:,} 张训练图像   /   "
          f"α = {dataset['dirichlet_alpha']}   /   {cfg['system']['time_budget_s']:g} 模拟秒   /   "
          f"{len(summary['seeds'])} 个配对开发种子", 12, muted)
    ax.set_ylim(-.55, 10.75)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.axvline(0, color="#8397A5", linewidth=1.2)
    ax.grid(axis="x", color="#DFE6EA", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, colors=muted, pad=8)
    ax.set_xlabel("验证集 Macro-F1 变化（百分点）", fontsize=12, color=muted, labelpad=10)

    def height(value):
        bottom, top = ax.get_ylim()
        return ax.get_position().y0 + (value - bottom) / (top - bottom) * ax.get_position().height

    for x, title in [(.71, "均差"), (.79, "胜出"), (.87, "WAN"), (.953, "总通信")]:
        label(x, height(10), title, color=muted, align="right")
    label(.043, height(10), "INT8 传输与速度配对", 14, teal, "bold")
    label(.043, height(5), "FP16 云下行与尾段平均", 14, teal, "bold")
    for (key, name), pos, values in zip(rows, y, changes, strict=True):
        row = pairs[key]
        center = float(values.mean())
        color = teal if center >= 0 else rust
        ax.hlines(pos, values.min(), values.max(), linewidth=2, color="#B8C7CF")
        ax.scatter(values, np.full_like(values, pos), color="#708FA1", s=36, zorder=2)
        ax.scatter(center, pos, color=color, edgecolors="white", marker="D", s=115, zorder=3)
        label(.043, height(pos), name, 12)
        label(.71, height(pos), f"{center:+.3f}", 13, color, "bold", "right")
        label(.79, height(pos), f"{row['positive_seeds']}/{len(values)}", align="right")
        for x, field in [(.87, "wan_mb"), (.953, "total_mb")]:
            delta = 100 * (row[f"candidate_{field}"] / row[f"baseline_{field}"] - 1)
            value = f"{delta:+.1f}%" if delta else "相同"
            label(x, height(pos), value, 12, muted, align="right")
    ax.margins(x=.075)
    label(.043, .038, "圆点表示逐种子变化，菱形表示均值。灰线连接最小值与最大值。通信变化相对本行改动前的方案计算。", 11, muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/team_val_summary.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures/team-combinations.png"))
    args = parser.parse_args()
    draw(json.loads(args.input.read_text(encoding="utf-8")), args.output)
