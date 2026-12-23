"""Plot the frozen, paired cloud direction study from its completed validation records."""

from __future__ import annotations

import argparse
from pathlib import Path

from plot import plt
from summarize_study import summarize

SEEDS = list(range(59, 71))
PAIRS = [
    ("速度配对，拉齐方向", "compact_aligned", "aligned_polar"),
    ("速度配对，平方根压缩", "compact_aligned", "aligned_root"),
    ("速度配对，延后放大", "compact_aligned", "aligned_raw_anchor"),
    ("随机配对，拉齐方向", "short_compact_cycle", "cycle_polar"),
    ("方向拉齐后，随机改为速度配对", "cycle_polar", "aligned_polar"),
]


def draw(pattern: str, output: Path) -> None:
    rows = [
        summarize(pattern, base, candidate=method, alpha=0.1, seeds=SEEDS)["comparisons"][0]
        for _, base, method in PAIRS
    ]
    primary = rows[0]
    profile = primary["direction_diagnostics"]
    ink, muted, teal, red = "#122F44", "#475F73", "#00766B", "#B14424"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    fig = plt.figure(figsize=(16, 9.6), facecolor="white")

    def label(x, y, text, size=13, color=ink, bold=False, align="left"):
        fig.text(x, y, text, fontsize=size, color=color, ha=align, va="center",
                 fontweight="bold" if bold else "normal")

    label(.042, .944, "改变云端更新方向，能提高多少 Macro-F1？", 22, bold=True)
    label(.96, .943, "Fashion-MNIST     /     开放验证集     /     α = 0.1     /     180 模拟秒",
          12, muted, align="right")
    label(.042, .874, "原速度配对加上方向拉齐后，每个新种子的得分变化（百分点）", 15, bold=True)

    ax = fig.add_axes([.068, .536, .542, .28])
    deltas = [100 * d for d in primary["paired_deltas"]]
    colors = [teal if d >= 0 else red for d in deltas]
    bars = ax.bar(SEEDS, deltas, color=colors, width=.66)
    ax.bar_label(bars, labels=[f"{d:+.2f}" for d in deltas], padding=5, fontsize=11, color=ink)
    ax.set_xticks(SEEDS)
    ax.margins(x=.01, y=.2)
    ax.axhline(0, color=muted, linewidth=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE4EA", linewidth=.8)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=11, colors=muted)
    ax.spines[:].set_visible(False)
    label(.678, .865, "平均变化", 14, muted, bold=True)
    direction_color = teal if primary["paired_delta"] >= 0 else red
    label(.675, .786, f"{100*primary['paired_delta']:+.2f} 个百分点", 27, direction_color, True)
    label(.678, .716, f"{primary['positive_seeds']} / {len(SEEDS)} 组胜出", 16, bold=True)
    label(.678, .646, "变换前后，每层更新长度不变。", 13, muted)
    label(.678, .598, "各层最强方向占总能量的比例", 13, muted)
    label(.678, .552, f"由 {profile['mean_top_energy_before']:.1%} 降至 {profile['mean_top_energy_after']:.1%}。",
          14, ink, True)

    label(.042, .427, "分别改变云端更新与设备排班", 15, bold=True)
    columns = [.413, .542, .665, .806, .94]
    for x, text in zip(columns, ["对照均分", "改后均分", "均差（百分点）", "配对 t 区间（95%）", "胜出"]):
        label(x, .427, text, 12, muted, align="center")
    for i, ((description, _, _), row) in enumerate(zip(PAIRS, rows)):
        y = .37 - i * .056
        if i % 2 == 0:
            fig.add_artist(plt.Rectangle((.033, y-.026), .935, .052, transform=fig.transFigure,
                                         color="#E2F2EF" if i == 0 else "#F1F5F8", lw=0))
        label(.042, y, description, 13, ink, i == 0)
        lo, hi = row["paired_t_95_ci"]
        values = [
            f"{row['baseline_f1']:.2%}", f"{row['candidate_f1']:.2%}",
            f"{100*row['paired_delta']:+.2f}", f"[{100*lo:+.2f}, {100*hi:+.2f}]",
            f"{row['positive_seeds']}/{len(SEEDS)}",
        ]
        for x, value in zip(columns, values):
            label(x, y, value, 13, ink, i == 0, "center")
    label(.042, .065, "前四行各自固定排班，训练步数、传输量和模拟用时逐次相同。最后一行改变排班，训练量可变。云端矩阵运算另测实际耗时。", 12, muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_gain_replication_*.jsonl")
    parser.add_argument("--output", type=Path, default=Path("docs/figures/zzr-cloud-direction.png"))
    args = parser.parse_args()
    draw(args.pattern, args.output)
