"""Recompute paired weak-backhaul results and plot service intervals or learning curves."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from plot import load_records, plt
from summarize_study import convergence


CONTROLS = {
    "direct_packed": "同步直连",
    "direct_pipeline_packed": "流水直连",
    "edge_packed_sync": "四站同步",
    "edge_packed": "两站缓冲",
}
UPLINKS = {
    "direct_pipeline_packed": "流水直连",
    "edge_packed": "三批位图",
    "edge_packed_k2": "两批位图",
    "edge_dual_rank_k2": "两批低秩",
}
MATCHED_WINDOW = {
    "direct_pipeline_ema16": "流水直连",
    "direct_rotation_ema16": "轮转直连",
    "edge_dual_sync": "四站同步",
    "edge_dual_ema16": "两站缓冲",
}
TARGET = 0.88


def summarize(records, methods, seeds):
    cfg = records[0]["config"]
    setup = cfg["system"]
    assert (setup["time_budget_s"], setup["wan_uplink_mbps"], setup["wan_downlink_mbps"]) == (180, 1, 2)
    assert cfg["training"]["eval_interval_s"] == 0
    groups = {}
    for method in methods:
        runs = sorted((r for r in records if r["method"] == method), key=lambda r: r["seed"])
        assert [r["seed"] for r in runs] == seeds, method
        for r in runs:
            assert r["split"] == "val" and r["status"] == "complete"
            assert r["config"] == cfg and r["environment"] == records[0]["environment"]
        hits = convergence(runs, targets=(TARGET,))["thresholds"][str(TARGET)]
        stats = {k: mean(r[k] for r in runs) for k in ("macro_f1", "accuracy", "cloud_syncs", "wan_mb", "total_mb")}
        stats.update(steps=mean(r["total_local_steps"] for r in runs), time=mean(r["total_time_s"] for r in runs))
        if hits["sustained"]["count"]:
            stats["stable_time"] = hits["sustained"]["time_s"]
        stats.update(stable=hits["sustained"]["count"], seconds=hits["mean_seconds_at_or_above"])
        print(method, {k: round(v, 5) for k, v in stats.items()})
        groups[method] = runs, stats
    return groups


def plot_budgets(records, visits, output):
    methods = {
        "direct_pipeline_packed": ("流水直连", "#406da8", "--", 8),
        "direct_rotation": ("轮转直连", "#20406c", "-", 8),
        "edge_dual_sync": ("四站同步", "#c96424", "--", 16),
        "edge_dual_rank_k2": ("两站缓冲", "#008377", "-", 8),
    }
    seeds = sorted({r["seed"] for r in records if r["method"] == "fedavg"})
    classic = ["fedavg", "fedprox", "scaffold", "track_a_hierfl"]
    print("180 simulated seconds")
    timed = summarize(records, [*classic, *methods], seeds)
    print("Matched visits")
    fixed = summarize(visits, methods, seeds)
    count = visits[0]["config"]["system"]["visit_budget"]
    base = records[0]["config"]
    assert visits[0]["config"] == {**base, "system": {**base["system"], "visit_budget": count}}
    assert records[0]["environment"] == visits[0]["environment"]
    assert not any(k.endswith("_budget_bytes") for k in base["system"])
    assert base["dataset"]["num_clients"] == 24 and base["dataset"]["num_edges"] == 4

    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
    ink, muted = "#102c40", "#496476"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.25), sharey=True)
    fig.subplots_adjust(left=.075, right=.974, bottom=.215, top=.736, wspace=.11)
    fig.text(.046, .906, "同样的时限与同样的训练量，模型学得有多快？", size=19, color=ink, weight="bold")
    fig.text(.047, .848, f"Fashion-MNIST 验证集   /   24 台终端，4 个站点   /   WAN 上行 1、下行 2 Mbps   /   {len(seeds)} 个配对种子",
             color=muted, size=11.3)
    for name, (label, color, style, width) in methods.items():
        curves = [r["curve"] for r in timed[name][0]]
        grid = np.unique([p["time_s"] for c in curves for p in c] + [180.])
        scores = []
        for curve in curves:
            times = [p["time_s"] for p in curve]
            values = np.array([p["macro_f1"] for p in curve])
            scores.append(values[np.searchsorted(times, grid, side="right") - 1])
        axes[0].step(grid, np.mean(scores, axis=0), where="post", label=label, color=color, ls=style, lw=1.7)
        runs = fixed[name][0]
        assert all(r["cloud_syncs"] * width == count and r["total_local_steps"] == 4 * count for r in runs)
        assert all(len(r["curve"]) == r["cloud_syncs"] + 1 for r in runs)
        scores = [[p["macro_f1"] for p in r["curve"]] for r in runs]
        axes[1].step(np.arange(0, count + 1, width), np.mean(scores, axis=0),
                     where="post", color=color, ls=style, lw=1.7)

    for ax, title, limit, xlabel in zip(
        axes, ("固定 180 秒，按时间退火", f"固定 {4 * count:,} 步，按访问进度退火"),
        (180, count), ("模拟时间（秒）", "已聚合的终端访问次数（每次 4 步）"),
    ):
        ax.set_title(title, loc="left", fontsize=13, color=ink, pad=13, weight="bold")
        ax.set(xlim=(0, limit), xticks=np.linspace(0, limit, 7), ylim=(.70, .92))
        ax.set_yticks([.70, .75, .80, .85, .88, .90, .92])
        ax.set_xlabel(xlabel, fontsize=11, labelpad=7, color=ink)
        ax.tick_params(length=0, pad=7, colors=muted, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(color="#e2eaf0", linewidth=.7)
        ax.axhline(TARGET, color="#8594a1", ls=":", lw=1.2, zorder=1)
    axes[0].set_ylabel("平均 Macro-F1", color=ink, labelpad=9, size=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(.5, .023), handlelength=3, frameon=False, fontsize=11)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="One complete set of matched validation runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--uplinks", action="store_true", help="Compare gateway codecs and reporting periods")
    mode.add_argument("--matched-window", action="store_true", help="Match the readout half-life at 128 visits")
    mode.add_argument("--visits", type=Path, nargs="+", help="Matched fixed-visit logs for the time vs work plot")
    args = parser.parse_args()
    records = [r for path in args.logs for r in load_records(path)]
    if args.visits:
        fixed = [r for path in args.visits for r in load_records(path)]
        plot_budgets(records, fixed, "docs/figures/budgets.png")
        return
    if args.matched_window:
        controls = MATCHED_WINDOW
        methods = list(controls)
        seeds = list(range(457, 465))
        title = "预测半衰期同为 128 台次时，模型能达标多久？"
        filename = "matched_window"
    elif args.uplinks:
        controls = UPLINKS
        methods = list(controls)
        seeds = list(range(457, 465))
        title = "网关改用低秩回传，八次训练的达标时长都增加"
        filename = "uplinks"
    else:
        controls = CONTROLS
        methods = ["fedavg", "fedprox", "scaffold", "track_a_hierfl", *controls]
        seeds = list(range(441, 449))
        title = "弱回传下，两站缓冲达标更久，站内通信也更多"
        filename = "service"
    groups = summarize(records, methods, seeds)

    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
    ink, muted, blue, teal = "#102c40", "#496476", "#175681", "#047767"
    fig = plt.figure(figsize=(13.5, 6.75), facecolor="white")
    fig.text(.045, .905, title, size=20, color=ink, weight="bold")
    fig.text(.046, .84, "Fashion-MNIST 验证集   /   24 台终端，4 个站点   /   WAN 上行 1、下行 2 Mbps   /   同一组 8 个开发种子",
             color=muted, size=11.5)
    for x, name in ((.046, "部署方式"), (.161, "Macro-F1 ≥ 0.88 的时段"), (.501, "平均时长"), (.621, "平均流量（MiB）"), (.853, "WAN / 总计")):
        fig.text(x, .748, name, color=ink, weight="bold", size=11.5)
    timeline = fig.add_axes([.16, .218, .313, .49])
    traffic = fig.add_axes([.622, .218, .205, .49])
    for panel in (timeline, traffic):
        panel.set(ylim=(-.5, 3.5), yticks=[])
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6, colors=muted, labelsize=10.5)
        panel.set_axisbelow(True)
        panel.grid(axis="x", color="#e3eaf0")
    timeline.set(xlim=(0, 180), xticks=range(0, 181, 30))
    timeline.set_xlabel("模拟时间（秒）", color=muted, labelpad=6)
    traffic.set(xlim=(0, 80), xticks=range(0, 81, 20))
    for y, (method, label) in zip(range(3, -1, -1), controls.items()):
        runs, stats = groups[method]
        for i, r in enumerate(runs):
            row = y + .27 - .078 * i
            curve = r["curve"]
            ends = [p["time_s"] for p in curve[1:]] + [r["time_budget_s"]]
            spans = [(p["time_s"], end - p["time_s"]) for p, end in zip(curve, ends) if p["macro_f1"] >= TARGET]
            timeline.broken_barh([(0, 180)], (row, .061), color="#eaf0f4", lw=0)
            timeline.broken_barh(spans, (row, .061), color=teal, lw=0)
        wan, total = stats["wan_mb"], stats["total_mb"]
        traffic.barh(y, wan, height=.4, color=blue)
        traffic.barh(y, total - wan, left=wan, height=.4, color="#9bc4da")
        for x, text in ((.046, label), (.505, f"{stats['seconds']:.1f} 秒"), (.854, f"{wan:.2f} / {total:.2f}")):
            fig.text(x, .218 + .49 * (y + .5) / 4, text, color=ink, va="center", size=11.5)

    fig.text(.046, .058, f"左图每行对应一个种子（{seeds[0]}–{seeds[-1]}），绿色表示当时可用的模型达标，回落时停止计时。右图深蓝为 WAN，浅蓝为 LAN。",
             size=10.6, color=muted)
    fig.savefig(f"docs/figures/{filename}.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
