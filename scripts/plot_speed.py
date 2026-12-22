"""Show global speed grouping and every signed difference in the validation cohort."""

from __future__ import annotations

import argparse
from pathlib import Path

from plot import load_records, plt
from plot_schedule import first_cycle
from summarize_study import summarize

from core.network import build_client_multipliers

NAMES = {
    "short_compact_cycle": "随机遍历",
    "short_compact": "普通抽样",
    "compact_aligned": "原速度配对",
    "shuffled_slots": "同名额打乱",
    "speed_batches": "全局分批",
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
    speed, old = "speed_batches", "compact_aligned"
    pairs = [(speed, base) for base in NAMES if base != speed]
    pairs.extend([(old, "short_compact_cycle"), (old, "short_compact")])
    results = {
        (method, base): summarize(pattern, base, candidate=method, seeds=seeds,
                                  alpha=.1)["comparisons"][0]
        for method, base in pairs
    }
    main = results[speed, "short_compact_cycle"]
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
    fig = plt.figure(figsize=(17, 11), facecolor="white")

    def label(x, y, s, size=13, color=ink, *, bold=False, align="left"):
        fig.text(x, y, s, fontsize=size, color=color, ha=align, va="center",
                 fontweight="bold" if bold else "normal")

    label(.043, .952, "按速度安排设备，能稳定提高得分吗？", 23, bold=True)
    label(.956, .949, "Fashion-MNIST    /    开放验证集    /    α = 0.1", 12, grey, align="right")
    label(.043, .898, f"种子 {seeds[0]} 的首个云周期。每批共 8 台，每台训练 4 步。下图只标计算时间，实验另计各条链路的通信时间。", 13, grey)
    for i, (method, title) in enumerate([
        ("compact_aligned", "原速度配对，每个边缘选两台"),
        ("speed_batches", "全局分批，每批只选同一档"),
    ]):
        first_cycle(fig.add_axes([.04 + i*.475, .585, .438, .286]), samples[method], title)

    label(.043, .548, "同一随机种子下的 Macro-F1 差值", 17, bold=True)
    label(.957, .547, "单位为百分点，正数表示减号前的方法得分更高", 12, grey, align="right")
    label(.043, .495, "方法 − 对照", 12, grey)
    left = .203
    width = .501 / len(seeds)
    for j, seed in enumerate(seeds):
        suffix = "*" if missing_tier(cfg, seed) else ""
        label(left+(j+.5)*width, .495, f"{seed}{suffix}", 12, grey, align="center")
    for x, caption in ((.742, "均差"), (.843, "95% 配对 t 区间"), (.938, "胜出")):
        label(x, .495, caption, 12, grey, align="center")

    for i, (method, base) in enumerate(pairs):
        row = results[method, base]
        y = .448 - .05*i - (.013 if method == old else 0)
        label(.043, y, f"{NAMES[method]} − {NAMES[base]}", 12, bold=i == 0)
        for j, delta in enumerate(row["paired_deltas"]):
            bg, fg = ("#daf1ea", "#05665f") if delta > 0 else ("#fbe8de", "#a43d1b")
            if delta == 0:
                bg, fg = "#eef2f5", grey
            x = left+j*width
            fig.add_artist(plt.Rectangle((x+.001, y-.022), width-.002, .044,
                                         transform=fig.transFigure, color=bg, lw=0))
            label(x+width/2, y, f"{100*delta:+.2f}", 10.5, fg, align="center")
        lo, hi = row["paired_t_95_ci"]
        label(.742, y, f"{100*row['paired_delta']:+.2f}", 13, bold=True, align="center")
        label(.843, y, f"[{100*lo:+.3f}, {100*hi:+.3f}]", 11.5, align="center")
        label(.938, y, f"{row['positive_seeds']}/{len(seeds)}", 13, bold=True, align="center")

    label(.043, .121, "* 表示至少一个边缘缺少某档设备。前四行是事先登记的比较，末两行在看到前四组结果后追加。", 11.5, grey)
    label(.043, .060, "180 模拟秒内的平均云同步次数与总通信量", 13, bold=True)
    for x, method in zip((.34, .55, .77), ("short_compact_cycle", old, speed)):
        row = results[speed, method] if method != speed else main
        prefix = "baseline" if method != speed else "candidate"
        label(x, .06, f"{NAMES[method]}   {row[prefix+'_cloud_syncs']:.1f} 次  /  "
              f"{row[prefix+'_total_mb']:.1f} MiB", 12.5, bold=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_speed_replicate_*.jsonl")
    parser.add_argument("--output", type=Path, default=Path("docs/figures/zzr-speed-stability.png"))
    args = parser.parse_args()
    draw(args.pattern, args.output, list(range(47, 59)))
