"""Compare gateway update timing using paired validation checkpoints."""

from pathlib import Path

import numpy as np

from plot import load_records, plt


def main():
    rows = load_records(Path("results/gpu_buffer_check.jsonl"))
    rows += load_records(Path("results/gpu_timed_ema.jsonl"))
    methods = [
        ("edge_buffer4", "四站同步", "#689ac8", None),
        ("edge_buffer4_ema", "四站同步 + 平滑", "#155486", "o"),
        ("edge_buffer2_decay", "两站缓冲", "#e5976c", None),
        ("edge_buffer2_ema", "两站缓冲 + 平滑", "#bb491e", "s"),
    ]
    seeds = [425, 426, 427, 428]
    plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=.072, right=.965, bottom=.20, top=.72, wspace=.25)
    fig.text(.058, .90, "四站同步与两站缓冲的收敛曲线", color="#102c40", size=19, weight="bold")
    fig.text(.06, .829, "Fashion-MNIST   /   α = 0.1   /   180 模拟秒   /   开发种子 425–428 均值   /   平滑只用于云端预测",
             color="#486476", size=11)
    for name, label, color, marker in methods:
        runs = sorted([r for r in rows if r["method"] == name], key=lambda r: r["seed"])
        assert [r["seed"] for r in runs] == seeds
        assert all(r["split"] == "val" and r["config"] == rows[0]["config"] for r in runs)
        # Use the actual observation time at each checkpoint, not the nominal threshold.
        times, scores = np.mean([
            [(p["time_s"], p["macro_f1"]) for p in r["curve"][1:]] for r in runs
        ], axis=0).T
        for ax in axes:
            ax.plot(times, scores, color=color, marker=marker, label=label,
                    ls="-" if marker else "--", lw=2, ms=4.6, markerfacecolor="white",
                    markeredgewidth=1.4, zorder=3 if marker else 2)
    for ax, title in zip(axes, ["从第一次训练后评测开始", "最后 60 秒放大"]):
        ax.set_title(title, loc="left", fontsize=12, pad=10, color="#102c40")
        ax.grid(axis="y", color="#dce6eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors="#486476")
        ax.set_xlabel("模拟时间（秒）", labelpad=6, color="#486476")
    axes[0].set_ylabel("验证集 Macro-F1", labelpad=6, color="#486476")
    axes[0].set(xlim=(7, 183), xticks=[10, 30, 60, 90, 120, 150, 180], ylim=(.54, .924))
    axes[1].set(xlim=(119, 181), xticks=range(120, 181, 10), ylim=(.86, .91))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               frameon=False, fontsize=11, bbox_to_anchor=(.5, .005))
    fig.savefig("docs/figures/gateway-convergence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
