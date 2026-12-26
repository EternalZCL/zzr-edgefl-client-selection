"""Recompute the paired weak-backhaul benchmark and plot time above the F1 target."""

import argparse
from pathlib import Path
from statistics import mean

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
        stats.update(stable=hits["sustained"]["count"], seconds=hits["mean_seconds_at_or_above"])
        print(method, {k: round(v, 5) for k, v in stats.items()})
        groups[method] = runs, stats
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="One complete set of matched validation runs")
    parser.add_argument("--uplinks", action="store_true", help="Compare gateway codecs and reporting periods")
    args = parser.parse_args()
    if args.uplinks:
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
    groups = summarize([r for path in args.logs for r in load_records(path)], methods, seeds)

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
