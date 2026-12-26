"""Display time-dependent model quality and paired endpoint differences under WAN caps."""

from pathlib import Path
from statistics import mean

import numpy as np

from assess_topology import add_gateway_reference, assess
from plot import load_records, plt
from tracks.topology import DIRECT, GATEWAY


def paired(*phases, reference):
    rows = [r for phase in phases for r in load_records(Path("results") / f"{phase}.jsonl")
            if r["method"] == DIRECT]
    rows = add_gateway_reference(rows, reference) if "wan_budget_bytes" in rows[0]["config"]["system"] else rows + reference
    result = assess(rows)
    if [r["seed"] for r in result["decisions"]] != list(range(441, 449)):
        raise ValueError("Expected the eight matched seeds 441–448")
    return rows, result


def main():
    reference = [r for r in load_records(Path("results/gpu_rep441.jsonl")) if r["method"] == GATEWAY]
    runs, tight = paired("gpu_cap32a441", "gpu_cap32a445", reference=reference)
    _, loose = paired("gpu_cap64a441", reference=reference)
    _, original = paired("gpu_pipe441", reference=reference)

    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
    ink, muted, blue, teal = "#102c40", "#496476", "#175681", "#047767"
    fig = plt.figure(figsize=(13.5, 6.35), facecolor="white")
    fig.text(.048, .902, "回传流量受限时，较早领先的直连可能提前停训", color=ink, size=20, weight="bold")
    fig.text(.049, .837, "Fashion-MNIST 验证集   /   同一组 8 个开发种子   /   180 模拟秒   /   固定上下行 5 和 10 Mbps",
             color=muted, size=11.5)
    fig.text(.049, .74, "32 MiB 上限下可用模型的平均 Macro-F1", color=ink, size=12, weight="bold")
    fig.text(.628, .74, "终点差值  ·  两站缓冲减流水直连（百分点）", color=ink, size=12, weight="bold")
    curve = fig.add_axes([.085, .232, .467, .437])
    delta = fig.add_axes([.662, .232, .288, .437])
    for ax in (curve, delta):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=muted, labelsize=10.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2eaf0")

    times = np.arange(20, 181)
    for method, color, label in ((DIRECT, blue, "流水直连"), (GATEWAY, teal, "两站缓冲")):
        held = []
        for r in runs:
            if r["method"] == method:
                points = r["curve"]
                idx = np.searchsorted([p["time_s"] for p in points], times, side="right") - 1
                held.append(np.array([p["macro_f1"] for p in points])[idx])
        values = np.mean(held, axis=0)
        curve.plot(times, values, color=color, lw=2.5, label=label)
        curve.text(182, values[-1], f"{values[-1]:.4f}", color=color, size=10, va="center")
    curve.set(xlim=(20, 180), xticks=(20, 40, 60, 90, 120, 150, 180), ylim=(.71, .91), yticks=np.arange(.72, .91, .04))
    stops = [r["total_time_s"] for r in runs if r["method"] == DIRECT]
    curve.axvspan(min(stops), max(stops), color=blue, alpha=.1, lw=0)
    curve.text(max(stops) + 2, .755, "直连用尽可发送的整批额度", size=10, color=blue)
    curve.legend(loc="lower right", frameon=False, ncol=2, labelcolor=ink)
    curve.set_xlabel("模拟时间（秒）", color=muted, labelpad=7)

    delta.set(xlim=(-.55, 2.55), ylim=(-2, 3.55), yticks=range(-2, 4))
    delta.set_xticks([0, 1, 2], ["32 MiB", "64 MiB", "不限量"])
    delta.axhline(0, lw=1.3, color="#72879a")
    for i, result in enumerate([tight, loose, original]):
        differences = [100 * (d["gateway_f1"] - d["direct_f1"]) for d in result["decisions"]]
        average = mean(differences)
        color = teal if average > 0 else blue
        delta.scatter(i + np.linspace(-.17, .17, len(differences)), differences, color="#a3bac9", s=31)
        delta.plot([i - .24, i + .24], [average, average], color=color, lw=3.2)
        delta.text(i, max(differences) + .15, f"{average:+.2f}", ha="center", color=color, weight="bold", size=11.5)
    delta.set_xlabel("WAN 上下行合计上限", color=muted, labelpad=7)
    fig.text(.049, .063, "左图从第 20 秒起逐秒读取当时的最新模型，蓝色区间为直连停止训练的时刻范围。右图每点为一个种子，横线为均值。", color=muted, size=10.7)
    fig.savefig("docs/figures/wan-budget.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
