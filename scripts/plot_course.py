"""Draw the course schedule, paired test differences or validation curves."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import t

from acceptance import SEEDS as TEST_SEEDS
from course import DIRECT, GATEWAY, ROTATION, SEEDS, SYNC, TARGET, study_config
from plot import held_scores, load_records, plt
from summarize_study import convergence


MATCHED = {
    DIRECT: ("流水直连", "#406da8", "--", 8),
    SYNC: ("四站同步", "#c96424", "--", 16),
    GATEWAY: ("两站缓冲", "#008377", "-", 8),
}


def work_schedule(cfg, seed, method, *, balanced):
    """Replay only system events. The first report of each site illustrates the timeline."""
    from core.model import build_model
    from core.network import SAMPLE_COUNT_BYTES, build_accountant
    from scripts.check_schedule import packed_size, ranked_size
    from tracks import COURSE_GATEWAYS
    from tracks.edge_events import training_events
    from tracks.scheduling import client_batches, local_step_counts

    opts = COURSE_GATEWAYS[method]
    sites = cfg["dataset"]["num_edges"]
    size = cfg["dataset"]["num_clients"] // sites
    edges = {i: list(range(i * size, (i + 1) * size)) for i in range(sites)}
    meter = build_accountant(cfg, edges, seed)
    model = build_model(cfg["model"]["num_classes"]).state_dict()
    down = packed_size(sum(v.numel() for v in model.values()), opts["lan_bits"], opts["pack_trits"])
    up = ranked_size(model, opts["client_rank"], opts.get("factor_bits", 8)) + SAMPLE_COUNT_BYTES
    steps = local_step_counts(meter, opts.get("local_steps", 10), opts["local_step_policy"])
    rounds = opts["edge_rounds_per_cloud"]
    width = opts.get("clients_per_edge", 2)
    visits = cfg["system"]["visit_budget"]
    schedule = client_batches(edges, meter.client_multipliers, seed=seed, sampling=opts["client_sampling"],
                              clients_per_edge=width, edge_rounds_per_cloud=rounds)
    events = training_events(meter, schedule, list(edges), steps, rounds, down, up, down, up,
                             opts["cloud_buffer"], report_budget=visits // (width * rounds),
                             balance_sites=balanced, clients_per_edge=width)
    ready, first = {}, {}
    batches = {eid: [] for eid in edges}
    for batch, selected, responding in events:
        for eid, clients in selected.items():
            batches[eid].append(tuple(clients))
            if batch == rounds - 1:
                ready[eid] = meter.total_time_s
        if responding:
            grouped = max(ready[e] for e in responding)
            for eid in responding:
                first.setdefault(eid, (ready[eid], grouped, meter.total_time_s))
    assert meter.total_local_steps == 4 * visits
    return meter, batches, first


def plot_schedule(output):
    cfg = study_config("work", "cpu")
    times = []
    for seed in TEST_SEEDS:
        sync, visits, sync_first = work_schedule(cfg, seed, SYNC, balanced=False)
        equal, matched, _ = work_schedule(cfg, seed, GATEWAY, balanced=True)
        pair, _, pair_first = work_schedule(cfg, seed, GATEWAY, balanced=False)
        assert visits == matched
        assert sync.lan_bytes == equal.lan_bytes == pair.lan_bytes
        assert sync.wan_bytes == equal.wan_bytes == pair.wan_bytes
        times.append([m.total_time_s for m in (sync, equal, pair)])
        if seed == TEST_SEEDS[0]:
            example = sync_first, pair_first
    print("seed   four-site   equal per site   two-site (seconds)")
    for seed, row in zip((*TEST_SEEDS, "mean"), [*times, np.mean(times, axis=0)]):
        print(f"{seed!s:4} {row[0]:11.3f} {row[1]:16.3f} {row[2]:10.3f}")

    ink, muted = "#102c40", "#496476"
    colors = ("#406da8", "#f0bd70", "#008377")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.subplots_adjust(left=.091, right=.974, top=.69, bottom=.25, wspace=.235)
    fig.text(.042, .892, "同样四份站点报告，谁能先开始下一轮？", color=ink, size=19, weight="bold")
    fig.text(.043, .803, f"弱回传排班回放    /    种子 {TEST_SEEDS[0]}    /    每站只画首份报告，条形结束时该站收到云端回复",
             color=muted, size=11)
    for ax, first, title in zip(axes, example, ("四站同步", "两站缓冲")):
        sites = sorted(first, key=first.get)
        for y, eid in enumerate(sites):
            start = 0
            for end, color in zip(first[eid], colors):
                ax.barh(y, end - start, left=start, height=.55, color=color)
                start = end
            ax.text(end + .025, y, f"{end:.3f} s", va="center", color=ink, size=10.5)
        ax.set_title(title, loc="left", pad=9, color=ink, weight="bold", size=13)
        ax.set(xlim=(0, 1.6), xticks=np.arange(0, 1.61, .4), ylim=(3.5, -.5))
        ax.set_yticks(range(4), [f"站点 {e}" for e in sites])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2eaf0")
        ax.tick_params(length=0, pad=7, colors=muted, labelsize=10.5)
        ax.set_xlabel("模拟时间（秒）", color=muted, labelpad=5)
    fig.legend(axes[0].containers[:3], ["站内训练与通信", "等待其他站点", "回传与等待云端回复"],
               loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def plot_test(source, output):
    with source.open(encoding="utf8", newline="") as stream:
        f1 = {(r["study"], r["method"], int(r["seed"])): float(r["macro_f1"])
              for r in csv.DictReader(stream)}
    comparisons = [
        ("weak", DIRECT, "弱回传", "流水直连"),
        ("weak", ROTATION, "弱回传", "INT4 轮转直连"),
        ("weak", SYNC, "弱回传", "四站同步"),
        ("work", SYNC, "等训练量", "四站同步"),
        ("cap", DIRECT, "总量 32 MiB", "流水直连"),
        ("fast", DIRECT, "快回传", "流水直连"),
    ]
    ink, muted, teal, blue = "#102c40", "#496476", "#008377", "#406da8"
    fig = plt.figure(figsize=(13, 6.15), facecolor="white")
    fig.text(.042, .9, "两站缓冲的优势在哪些条件下出现？", size=19, weight="bold", color=ink)
    fig.text(.043, .836, "Fashion-MNIST 官方测试集    /    每个点对应一个配对种子    /    菱形为均值，横线为 95% 配对 t 区间",
             size=11, color=muted)
    for x, label in ((.043, "实验条件"), (.16, "对照方法"), (.33, "两站缓冲减去对照的 Macro-F1（百分点）"), (.822, "均值"), (.917, "胜次")):
        fig.text(x, .733, label, color=ink, weight="bold", size=11)
    ax = fig.add_axes([.33, .18, .45, .526])
    ax.set(xlim=(-2.25, 2.6), ylim=(-.5, 5.5), yticks=[], xticks=range(-2, 3))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=muted, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2eaf0")
    ax.axvline(0, color="#7991a1", lw=1.2)
    ax.axhline(2.5, color="#d5e1e8", lw=1)
    for y, (study, method, title, label) in enumerate(reversed(comparisons)):
        diffs = np.array([100 * (f1[study, GATEWAY, s] - f1[study, method, s]) for s in TEST_SEEDS])
        center = diffs.mean()
        n = len(diffs)
        radius = t.ppf(.975, n - 1) * diffs.std(ddof=1) / n**.5
        color = teal if center > 0 else blue
        ax.errorbar(center, y, xerr=radius, fmt="D", color=color, capsize=4, lw=2, ms=7)
        ax.scatter(diffs, y + np.linspace(-.2, .2, n), s=30, color=color, edgecolors="white", lw=.6, zorder=3)
        row = .18 + .526 * (y + .5) / len(comparisons)
        for x, text in ((.043, title), (.16, label), (.822, f"{center:+.3f}"), (.917, f"{sum(diffs > 0)}/{n}")):
            fig.text(x, row, text, color=ink, va="center", size=11.5)
    fig.text(.33, .052, "← 对照更高", size=10.5, color=muted)
    fig.text(.78, .052, "两站缓冲更高 →", size=10.5, color=muted, ha="right")
    fig.savefig(output, dpi=140)
    plt.close(fig)


def paired_runs(records, methods):
    groups = {}
    for method in methods:
        runs = sorted((r for r in records if r["method"] == method), key=lambda r: r["seed"])
        if tuple(r["seed"] for r in runs) != SEEDS:
            raise ValueError(f"Expected all course seeds for {method}")
        for r in runs:
            if r["split"] != "val" or r["status"] != "complete" or r["config"]["training"]["eval_interval_s"] != 0:
                raise ValueError(f"Expected one validation score per update for {method}")
            if r["config"] != records[0]["config"] or r["environment"] != records[0]["environment"]:
                raise ValueError("All plotted runs must share the same configuration and environment")
        groups[method] = runs
    return groups


def plot_budgets(timed, fixed, count, output):
    ink, muted = "#102c40", "#496476"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.25), sharey=True)
    fig.subplots_adjust(left=.075, right=.974, bottom=.215, top=.736, wspace=.11)
    fig.text(.046, .906, "同样的时限与同样的训练量，模型学得有多快？", size=19, color=ink, weight="bold")
    fig.text(.047, .848, f"Fashion-MNIST 验证集   /   24 台终端，4 个站点   /   WAN 上行 1、下行 2 Mbps   /   {len(SEEDS)} 个配对种子",
             color=muted, size=11.3)
    for name, (label, color, style, width) in MATCHED.items():
        grid, scores = held_scores(timed[name])
        axes[0].step(grid, np.mean(scores, axis=0), where="post", label=label, color=color, ls=style, lw=1.7)
        runs = fixed[name]
        assert all(r["cloud_syncs"] * width == count and r["total_local_steps"] == 4 * count for r in runs)
        # Time-limited runs can have a final score after a paid LAN tail. Fixed work has no tail.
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
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.5, .023), handlelength=3, frameon=False, fontsize=11)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def plot_availability(groups, output):
    controls = {DIRECT: "流水直连", ROTATION: "INT4 轮转直连", SYNC: "四站同步", GATEWAY: "两站缓冲"}
    title = "弱回传下，模型能达标多久？"
    ink, muted, blue, teal = "#102c40", "#496476", "#175681", "#047767"
    fig = plt.figure(figsize=(13.5, 6.75), facecolor="white")
    fig.text(.045, .905, title, size=20, color=ink, weight="bold")
    fig.text(.046, .84, "Fashion-MNIST 验证集   /   24 台终端，4 个站点   /   WAN 上行 1、下行 2 Mbps   /   同一组 8 个开发种子",
             color=muted, size=11.5)
    for x, name in ((.046, "部署方式"), (.161, f"Macro-F1 ≥ {TARGET} 的时段"), (.501, "平均时长"), (.621, "平均流量（MiB）"), (.853, "WAN / 总计")):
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
        runs = groups[method]
        hits = convergence(runs, targets=(TARGET,))["thresholds"][str(TARGET)]
        seconds = hits["mean_seconds_at_or_above"]
        for i, r in enumerate(runs):
            row = y + .27 - .078 * i
            curve = r["curve"]
            ends = [p["time_s"] for p in curve[1:]] + [r["time_budget_s"]]
            spans = [(p["time_s"], end - p["time_s"]) for p, end in zip(curve, ends) if p["macro_f1"] >= TARGET]
            timeline.broken_barh([(0, 180)], (row, .061), color="#eaf0f4", lw=0)
            timeline.broken_barh(spans, (row, .061), color=teal, lw=0)
        wan = mean(r["wan_mb"] for r in runs)
        total = mean(r["total_mb"] for r in runs)
        traffic.barh(y, wan, height=.4, color=blue)
        traffic.barh(y, total - wan, left=wan, height=.4, color="#9bc4da")
        for x, text in ((.046, label), (.505, f"{seconds:.1f} 秒"), (.854, f"{wan:.2f} / {total:.2f}")):
            fig.text(x, .218 + .49 * (y + .5) / 4, text, color=ink, va="center", size=11.5)

    fig.text(.046, .058, f"左图每行对应一个种子（{SEEDS[0]}–{SEEDS[-1]}），绿色表示当时可用的模型达标，回落时停止计时。右图深蓝为 WAN，浅蓝为 LAN。",
             size=10.6, color=muted)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/course/all"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--test-csv", type=Path, help="Plot only the paired test endpoints from this CSV")
    source.add_argument("--schedule", action="store_true", help="Replay fixed-work timing without training or data")
    parser.add_argument("--outdir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.schedule:
        plot_schedule(args.outdir / "schedule.png")
        return
    if args.test_csv:
        plot_test(args.test_csv, args.outdir / "test.png")
        return
    timed = paired_runs(load_records(args.input / "weak.jsonl"), [*MATCHED, ROTATION])
    fixed = paired_runs(load_records(args.input / "work.jsonl"), MATCHED)
    weak, work = timed[DIRECT][0], fixed[DIRECT][0]
    system = weak["config"]["system"]
    visits = work["config"]["system"]["visit_budget"]
    assert (system["time_budget_s"], system["wan_uplink_mbps"], system["wan_downlink_mbps"]) == (180, 1, 2)
    assert not any(key.endswith("_budget_bytes") for key in system)
    assert weak["environment"] == work["environment"]
    assert work["config"] == {**weak["config"], "system": {**system, "visit_budget": visits}}
    plot_budgets(timed, fixed, visits, args.outdir / "budgets.png")
    plot_availability(timed, args.outdir / "availability.png")


if __name__ == "__main__":
    main()
