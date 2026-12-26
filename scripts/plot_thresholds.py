"""First and sustained validation targets for paired direct and gateway runs."""

from pathlib import Path

from plot import load_records, plt
from summarize_study import convergence


PAIRS = [
    ("直连 · 三值", "direct_ternary_down", "direct_ternary_ema8"),
    ("两站 · INT4", "edge_lan4", "edge_lan4_ema8"),
    ("两站 · 三值", "edge_ternary_links", "edge_links_ema8"),
]


def main() -> None:
    records = load_records(Path("results/gpu_dense437.jsonl")) + load_records(Path("results/gpu_smooth437.jsonl"))
    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
    ink, muted, blue, teal = "#102c40", "#486476", "#125079", "#067768"
    fig = plt.figure(figsize=(13.3, 6.5))
    fig.text(.043, .904, "稳定达到 0.88 需要多久、多少通信量", color=ink, size=20, weight="bold")
    fig.text(.045, .839, "Fashion-MNIST 验证集  /  α = 0.1  /  437–440 四个种子的均值  /  每次云更新均评分",
             color=muted, size=11.5)
    times = fig.add_axes([.242, .183, .358, .542])
    costs = fig.add_axes([.661, .183, .24, .542])
    for panel in (times, costs):
        panel.set(ylim=(-.6, 6.6), yticks=[])
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=5, colors=muted, labelsize=10)
        panel.grid(axis="x", color="#e3eaf0")
        panel.set_axisbelow(True)
    times.set(xlim=(65, 165), xticks=[70, 90, 110, 130, 150])
    costs.set(xlim=(0, 160), xticks=range(0, 161, 40))
    times.set_xlabel("模拟时间（秒）", labelpad=6, color=muted)
    costs.set_xlabel("稳定达标时的累计通信（MiB）", labelpad=6, color=muted)
    for x, label in ((.045, "拓扑与下行"), (.151, "平滑半衰期")):
        fig.text(x, .757, label, size=11.4, weight="bold", color=ink)
    for i, (label, original, longer) in enumerate(PAIRS):
        y = 6 - i * 2.6
        times.text(-.55, y - .42, label, va="center", color=ink, weight="bold",
                   transform=times.get_yaxis_transform(), size=12)
        for j, method in enumerate([original, longer]):
            rows = sorted((r for r in records if r["method"] == method), key=lambda r: r["seed"])
            assert [r["seed"] for r in rows] == [437, 438, 439, 440]
            assert all(r["split"] == "val" and r["config"] == records[0]["config"] for r in rows)
            stats = convergence(rows)["thresholds"]["0.88"]
            first, stable = stats["first"], stats["sustained"]
            assert stable["count"] == len(rows)
            row_y = y - j * .84
            color = teal if j else muted
            times.text(-.245, row_y, ["24 台次", "8 次更新"][j], va="center", color=color, size=11,
                       transform=times.get_yaxis_transform())
            a, b = first["time_s"], stable["time_s"]
            times.plot([a, b], [row_y] * 2, color=color, lw=2.3)
            for k, t in enumerate((a, b)):
                times.plot(t, row_y, "o", ms=8, mec=color, mfc=color if k else "white", mew=1.8,
                           label=["首次达到", "稳定达到"][k] if i == j == 0 else None)
                times.text(t + (2.6 if k else -2.6), row_y, f"{t:.1f}", va="center",
                           ha="left" if k else "right", color=color, size=10.8, weight="bold" if j else "normal")
            wan, total = stable["wan_mb"], stable["total_mb"]
            costs.barh(row_y, wan, height=.43, color=blue, label="广域网" if i == j == 0 else None)
            costs.barh(row_y, total - wan, left=wan, height=.43, color="#a3c8de",
                       label="局域网" if i == j == 0 else None)
            costs.text(1.025, row_y, f"{wan:.1f} / {total:.1f}", va="center", color=ink,
                       transform=costs.get_yaxis_transform(), size=10.6)
    for panel in (times, costs):
        panel.legend(loc="lower left", bbox_to_anchor=(-.02, 1.013), borderaxespad=0,
                     frameon=False, ncol=2, fontsize=11, labelcolor=ink, handlelength=1.25)
    fig.text(.907, .757, "WAN / 总计", weight="bold", color=ink, size=10.8)
    fig.text(.045, .038, "稳定达到指此后每次更新的 Macro-F1 均不低于 0.88，直到 180 秒预算结束。图中六种方案均四次达标。",
             color=muted, size=10.5)
    fig.savefig("docs/figures/thresholds.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
