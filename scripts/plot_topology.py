"""Show paired topology effects when only the shared WAN rates change."""

from pathlib import Path
from statistics import mean

from plot import load_records, plt
from summarize_study import convergence


def main() -> None:
    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
    ink, muted, blue, teal = "#102c40", "#496476", "#175681", "#047767"
    methods = ["direct_pipeline_decay", "edge_rank8_ef"]
    networks = [(5, "gpu_rep441"), (1, "gpu_slowrep441")]
    groups = []
    for rate, phase in networks:
        pipe = "gpu_pipe441" if rate == 5 else "gpu_pipeweak441"
        rows = load_records(Path(f"results/{phase}.jsonl")) + load_records(Path(f"results/{pipe}.jsonl"))
        for method in methods:
            runs = sorted((r for r in rows if r["method"] == method), key=lambda r: r["seed"])
            assert [r["seed"] for r in runs] == list(range(441, 449))
            for r in runs:
                assert r["split"] == "val" and r["status"] == "complete"
                cfg = r["config"]
                expected = groups[0][0]["config"] if groups else runs[0]["config"]
                system = {**expected["system"], "wan_uplink_mbps": rate, "wan_downlink_mbps": 2 * rate}
                assert cfg == {**expected, "system": system} and r["time_budget_s"] == 180
                assert cfg["training"]["eval_interval_s"] == 0
            groups.append(runs)

    fig = plt.figure(figsize=(13.5, 6.6), facecolor="white")
    fig.text(.048, .907, "回传带宽降低后，两站缓冲的相对得分上升", color=ink, size=20, weight="bold")
    fig.text(.049, .844, "Fashion-MNIST 验证集   /   441–448 同一组开发种子   /   180 模拟秒   /   终端秩 8 上传、残差反馈、按版本降权",
             color=muted, size=11.5)
    score = fig.add_axes([.086, .223, .297, .476])
    costs = fig.add_axes([.592, .223, .218, .476])
    for panel in (score, costs):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6, colors=muted, labelsize=10.5)
        panel.set_axisbelow(True)
    for x, title in ((.048, "两站缓冲相对流水直连的 F1 差（百分点）"), (.441, "链路和拓扑"),
                     (.591, "平均流量（MiB）"), (.823, "WAN / 总计"), (.919, "稳达 0.88")):
        fig.text(x, .755, title, color=ink, size=11.3, weight="bold")
    deltas = [
        [100 * (b["macro_f1"] - a["macro_f1"]) for a, b in zip(groups[i], groups[i + 1], strict=True)]
        for i in (0, 2)
    ]
    score.grid(axis="y", color="#e2eaf0")
    score.set(ylim=(-2, 2.15), yticks=[-2, -1, 0, 1, 2], xlim=(-.32, 1.32))
    score.set_xticks([0, 1], ["默认  5/10", "弱回传  1/2"])
    score.axhline(0, color="#7c8f9d", lw=1.3)
    for pair in zip(*deltas, strict=True):
        score.plot([0, 1], pair, color="#afc4d3", lw=1.4, marker="o", ms=5)
    averages = list(map(mean, deltas))
    score.plot([0, 1], averages, color=teal, lw=3.3, marker="o", ms=10, mec="white", mew=1.5)
    for i, value in enumerate(averages):
        score.text(i + (.05 if i else -.05), value, f"{value:+.2f}", color=teal,
                   va="center", ha="left" if i else "right", size=12, weight="bold")
    costs.set(xlim=(0, 105), xticks=range(0, 101, 25), ylim=(-.7, 4.1), yticks=[])
    costs.grid(axis="x", color="#e2eaf0")
    for i, (y, runs) in enumerate(zip((3.55, 2.62, .9, -.03), groups, strict=True)):
        site = ("流水直连", "两站缓冲")[i % 2]
        rate = "5/10" if i < 2 else "1/2"
        wan = mean(r["wan_mb"] for r in runs)
        total = mean(r["total_mb"] for r in runs)
        stable = convergence(runs)["thresholds"]["0.88"]["sustained"]
        costs.barh(y, wan, color=blue, height=.5)
        costs.barh(y, total - wan, left=wan, color="#a0c8df", height=.5)
        for x, label in ((-.69, rate), (-.41, site), (1.06, f"{wan:.1f} / {total:.1f}"),
                         (1.53, f"{stable['count']}/8")):
            costs.text(x, y, label, va="center", color=ink, size=11, transform=costs.get_yaxis_transform())
    fig.text(.049, .101, "左图每条细线为一个种子，粗线为均值。正值表示两站缓冲得分更高。右图深蓝为 WAN，浅蓝为 LAN。", color=muted, size=10.6)
    fig.text(.049, .046, "带宽按上行 / 下行列出，单位为 Mbps。稳达表示此后每次云更新的 Macro-F1 均达到 0.88，直到预算结束。", color=muted, size=10.6)
    fig.savefig("docs/figures/topology.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
