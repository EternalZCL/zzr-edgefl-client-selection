"""Reproduce the 55k paired WAN study, including the four planned sign tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from plot import load_records, plt
from summarize_study import compare_records


SEEDS = list(range(77, 89))
BASE = "aligned_polar"
CANDIDATES = ["polar_wan4", "polar_raw_wan4", "polar_common_wan4", "polar_speed_wan4"]
PATH = [
    ("保留前 15%，值改成四位", "polar_mask4_frame"),
    ("放开坐标筛选", "polar_up4_frame"),
    ("下行也改传四位差值", "polar_wan4_frame"),
    ("取消填充，缩短通信", "polar_wan4"),
    ("共同起点，保留三批总量", "polar_common_wan4"),
    ("按速度分批", "polar_speed_wan4"),
]


def summarize(records: list[dict]) -> dict:
    def pair(base: str, candidate: str) -> dict:
        result = compare_records(records, base, candidate=candidate, seeds=SEEDS, alpha=0.1)
        return result["comparisons"][0]

    primary = [pair(BASE, method) for method in CANDIDATES]
    # The original WAN comparison and three additional combinations form one family.
    adjusted = 0.0
    for i, row in enumerate(sorted(primary, key=lambda r: r["two_sided_sign_p"])):
        adjusted = max(adjusted, min(1.0, (len(primary) - i) * row["two_sided_sign_p"]))
        row["holm_sign_p"] = adjusted
        row["meets_dev_goal"] = (
            row["paired_delta"] >= 0.005 and row["positive_seeds"] >= 10
            and row["paired_t_95_ci"][0] > 0
        )

    steps = []
    base = BASE
    for _, method in PATH:
        steps.append(pair(base, method))
        base = method
    np.testing.assert_allclose(
        np.sum([row["paired_deltas"] for row in steps], axis=0), primary[-1]["paired_deltas"],
        rtol=0, atol=1e-12,
    )
    # Change the encoding under each edge rule at identical frame lengths.
    ordinary = pair(BASE, "polar_wan4_frame")
    common = pair("polar_common_sum", "polar_common_wan4_frame")
    interaction = [
        c - o for c, o in zip(common["paired_deltas"], ordinary["paired_deltas"], strict=True)
    ]
    n = len(interaction)
    width = t.ppf(0.975, n - 1) * stdev(interaction) / n**0.5
    return {
        "versus_baseline": primary,
        "steps": steps,
        "fixed_frame": [ordinary, common, pair(BASE, "polar_common_sum"),
                        pair("polar_wan4_frame", "polar_common_wan4_frame")],
        "interaction": {
            "paired_deltas": interaction, "mean": mean(interaction),
            "paired_t_95_ci": [mean(interaction) - width, mean(interaction) + width],
        },
        "unpadding_common": pair("polar_common_wan4_frame", "polar_common_wan4"),
        "common_vs_raw": pair("polar_raw_wan4", "polar_common_wan4"),
    }


def relative(row, field):
    return row[f"candidate_{field}"] / row[f"baseline_{field}"] - 1


def draw(data: dict, output: Path) -> None:
    common, speed = data["versus_baseline"][-2:]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    ink, muted = "#132F46", "#456276"
    teal, orange, faint = "#007767", "#BD4F2B", "#DCE9EE"
    fig = plt.figure(figsize=(15.6, 9.4), facecolor="white")

    def label(x, y, text, size=13, color=ink, weight="normal", align="left"):
        fig.text(x, y, text, color=color, fontsize=size, fontweight=weight, ha=align, va="center")

    label(.042, .937, "四位通信与速度排班的效果", 24, ink, "bold")
    label(.043, .884, "Fashion-MNIST    /    55,000 张训练图像    /    α = 0.1    /    180 模拟秒    /    开放验证集", 12, muted)
    label(.043, .808, "每个开发种子相对强基线的 Macro-F1 变化（百分点）", 15, ink, "bold")
    ax = fig.add_axes([.072, .525, .535, .222])
    x = np.arange(len(SEEDS))
    for offset, row, color, name in [
        (-.19, common, "#83B8C9", "四位通信 + 共同起点"),
        (.19, speed, teal, "再按速度分批"),
    ]:
        ax.bar(x + offset, np.array(row["paired_deltas"]) * 100, width=.34,
               label=name, color=color, zorder=2)
    ax.axhline(0, color=muted, lw=1)
    ax.set_xticks(x, SEEDS)
    ax.tick_params(labelsize=11, length=0, colors=muted, pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=faint, linewidth=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.22),
              fontsize=11, labelcolor=ink)
    fig.add_artist(plt.Line2D([.638, .638], [.514, .823], color=faint, lw=1))
    label(.668, .804, "速度组合对强基线", 15, ink, "bold")
    label(.665, .736, f"{100*speed['paired_delta']:+.3f} 个百分点", 24, teal, "bold")
    label(.669, .672, f"{speed['positive_seeds']}/{len(SEEDS)} 组提高    "
          f"{speed['baseline_f1']:.4f} → {speed['candidate_f1']:.4f}", 14)
    label(.669, .602, f"WAN {relative(speed, 'wan_mb'):+.1%}    总通信 {relative(speed, 'total_mb'):+.1%}", 13, orange, "bold")
    label(.669, .546, f"设备训练步数 {relative(speed, 'local_steps'):+.1%}", 13, muted)

    cols = [.37, .536, .698, .805, .913]
    label(.043, .427, "从强基线开始，每行只与上一步比较", 13, ink, "bold")
    for col, name in zip(cols, ["均差（百分点）", "配对 t 区间（95%）", "胜出", "SGD 步数", "WAN 流量"]):
        label(col, .427, name, 12, muted, align="center")
    for i, ((name, _), row) in enumerate(zip(PATH, data["steps"], strict=True)):
        y = .375 - i * .052
        if i % 2 == 0:
            fig.add_artist(plt.Rectangle((.033, y-.025), .934, .05, color="#F0F6F8",
                                         transform=fig.transFigure, lw=0))
        label(.043, y, name, 12)
        lo, hi = row["paired_t_95_ci"]
        values = [
            f"{row['paired_delta']*100:+.3f}", f"[{lo*100:+.3f}, {hi*100:+.3f}]",
            f"{row['positive_seeds']}/{len(SEEDS)}", f"{relative(row, 'local_steps'):+.1%}",
            f"{relative(row, 'wan_mb'):+.1%}",
        ]
        for col, value in zip(cols, values):
            label(col, y, value.replace("+0.0%", "0.0%"), 12, ink, align="center")
    label(.043, .047, "强基线为 aligned_polar。前三步实际补齐消息长度，逐次匹配计算量与通信量。最后三步依次缩短消息、改变边缘聚合、改变排班。", 11, muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr55_*.jsonl")
    parser.add_argument("--output", type=Path, default=Path("results/zzr55_effects.png"))
    parser.add_argument("--summary", type=Path, default=Path("results/zzr55_effects.json"))
    args = parser.parse_args()
    rows = [r for path in sorted(Path("results").glob(args.pattern)) for r in load_records(path)]
    study = summarize(rows)
    draw(study, args.output)
    args.summary.write_text(json.dumps(study, indent=2, ensure_ascii=False), encoding="utf-8")
