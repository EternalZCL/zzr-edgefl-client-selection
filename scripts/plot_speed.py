"""Show global speed grouping and every signed difference in the validation cohort."""

from __future__ import annotations

import argparse
from pathlib import Path

from plot import load_records, plt
from plot_schedule import first_cycle
from summarize_study import summarize

from core.network import build_client_multipliers

CONTROLS = {
    "short_compact_cycle": "随机遍历",
    "short_compact": "普通抽样",
    "compact_aligned": "原速度配对",
    "shuffled_slots": "同名额打乱",
}


def missing_tier(config: dict, seed: int) -> bool:
    ds = config["dataset"]
    tiers = config["system"]["compute_multipliers"]
    costs = build_client_multipliers(ds["num_clients"], tiers, seed)
    size = ds["num_clients"] // ds["num_edges"]
    return any(
        len({costs[i] for i in range(start, start + size)}) < len(tiers)
        for start in range(0, ds["num_clients"], size)
    )


def draw(pattern: str, output: Path, seeds: list[int]) -> None:
    results = {
        base: summarize(pattern, base, candidate="speed_batches", seeds=seeds,
                        alpha=.1)["comparisons"][0]
        for base in CONTROLS
    }
    main = results["short_compact_cycle"]
    seeds = main["seeds"]
    samples = {
        row["method"]: row
        for path in sorted(Path("results").glob(pattern)) for row in load_records(path)
        if row["seed"] == seeds[0] and row["method"] in ("compact_aligned", "speed_batches")
        and row["alpha"] == .1 and row["status"] == "complete"
    }
    cfg = samples["speed_batches"]["config"]
    if cfg["system"]["time_budget_s"] != 180:
        raise ValueError("Expected the 180-second development study")
    ink, grey = "#172f46", "#48607a"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    fig = plt.figure(figsize=(16, 10), facecolor="white")

    def label(x, y, s, size=13, color=ink, *, bold=False, align="left"):
        fig.text(x, y, s, fontsize=size, color=color, ha=align, va="center",
                 fontweight="bold" if bold else "normal")

    label(.043, .952, "同速设备一起训练，省下的时间换来多少提分？", 23, bold=True)
    label(.956, .949, "Fashion-MNIST    /    开放验证集    /    α = 0.1", 12, grey, align="right")
    label(.043, .898, f"种子 {seeds[0]} 的首个云周期。每批共 8 台，每台训练 4 步。下图只标计算时间，实验另计各条链路的通信时间。", 13, grey)
    for i, (method, title) in enumerate([
        ("compact_aligned", "原速度配对，每个边缘选两台"),
        ("speed_batches", "全局分批，每批只选同一档"),
    ]):
        first_cycle(fig.add_axes([.04 + i*.475, .557, .438, .312]), samples[method], title)

    label(.043, .511, "全局分批相对各对照的 Macro-F1 变化", 17, bold=True)
    label(.957, .51, "单位为百分点，正数表示全局分批得分更高", 12, grey, align="right")
    label(.043, .45, "对照 / 种子", 12, grey)
    left = .149
    width = .555 / len(seeds)
    for j, seed in enumerate(seeds):
        suffix = "*" if missing_tier(cfg, seed) else ""
        label(left+(j+.5)*width, .45, f"{seed}{suffix}", 12, grey, align="center")
    for x, caption in ((.742, "均差"), (.843, "95% 配对 t 区间"), (.938, "胜出")):
        label(x, .45, caption, 12, grey, align="center")

    for i, (base, title) in enumerate(CONTROLS.items()):
        row = results[base]
        y = .391 - .067*i
        label(.043, y, title, 13, bold=i == 0)
        for j, delta in enumerate(row["paired_deltas"]):
            bg, fg = ("#daf1ea", "#05665f") if delta > 0 else ("#fbe8de", "#a43d1b")
            if delta == 0:
                bg, fg = "#eef2f5", grey
            x = left+j*width
            fig.add_artist(plt.Rectangle((x+.001, y-.029), width-.002, .058,
                                         transform=fig.transFigure, color=bg, lw=0))
            label(x+width/2, y, f"{100*delta:+.2f}", 11, fg, align="center")
        lo, hi = row["paired_t_95_ci"]
        label(.742, y, f"{100*row['paired_delta']:+.2f}", 13, bold=True, align="center")
        label(.843, y, f"[{100*lo:+.2f}, {100*hi:+.2f}]", 12, align="center")
        label(.938, y, f"{row['positive_seeds']}/{len(seeds)}", 13, bold=True, align="center")

    label(.043, .113, "* 表示至少一个边缘缺少某档设备。区间按每个种子下两种方法的终点得分差计算。", 11.5, grey)
    label(.043, .058, f"180 模拟秒内，相比随机遍历，平均云同步从 {main['baseline_cloud_syncs']:.1f} 次增至 "
          f"{main['candidate_cloud_syncs']:.1f} 次，总通信从 {main['baseline_total_mb']:.1f} MiB 增至 "
          f"{main['candidate_total_mb']:.1f} MiB。", 14, bold=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_speed_replicate_*.jsonl")
    parser.add_argument("--output", type=Path, default=Path("docs/figures/zzr-speed-stability.png"))
    args = parser.parse_args()
    draw(args.pattern, args.output, list(range(47, 59)))
