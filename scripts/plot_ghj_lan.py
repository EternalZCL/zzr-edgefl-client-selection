"""Chinese figure for the fixed LAN/synchronization experiment and confirmation."""
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "results/ghj_lan"
summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
plan = json.loads((ROOT / "configs/ghj_lan_selection.json").read_text(encoding="utf-8"))
winner = plan["method"]
control = plan["experiment"]["control"]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})


def group(method, split="test", alpha=.1):
    return next(g for g in summary["groups"] if g["method"] == method and g["split"] == split and g["alpha"] == alpha)


fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
colors = ["#94a3b8", "#167d9a", "#db7533"]
methods = ["combined", control, winner]
names = ["原融合", "上一轮方案", "本轮方案"]
labels = ["LAN32 / 3轮", "LAN32 / 2轮", "LAN16 / 3轮", "LAN16 / 2轮"]
for i, method in enumerate(plan["experiment"]["screen_methods"]):
    g = group(method, "val")
    color = colors[2] if method == winner else colors[1]
    axes[0, 0].bar(i, g["macro_f1"]["mean"], yerr=g["macro_f1"]["population_sd"], color=color, capsize=4, width=.6)
    axes[0, 0].text(i, g["macro_f1"]["mean"] + g["macro_f1"]["population_sd"] + .006, f'{g["macro_f1"]["mean"]:.3f}', ha="center", fontsize=10)
axes[0, 0].set(xticks=range(4), xticklabels=labels, ylim=(.65, .87), ylabel="验证 Macro-F1", title="开发集 2×2 消融（种子1/2）")
seeds = plan["experiment"]["confirmation_seeds"]
for method, name, color in zip(methods, names, colors):
    g = group(method)
    values = [g["macro_f1"]["by_seed"][str(s)] for s in seeds]
    axes[0, 1].plot(range(len(seeds)), values, "o-", color=color, label=f'{name}（均值 {statistics.mean(values):.3f}）')
axes[0, 1].set(xticks=range(len(seeds)), xticklabels=seeds, xlabel="预先固定的新随机种子", ylabel="测试 Macro-F1", title="冻结后确认：配对观察每个种子")
axes[0, 1].legend(frameon=False, fontsize=9)
for i, method in enumerate(methods):
    g = group(method)
    wan, lan = g["wan_mb"]["mean"], g["lan_mb"]["mean"]
    axes[1, 0].bar(i, wan, color="#167d9a", label="WAN" if i == 0 else None)
    axes[1, 0].bar(i, lan, bottom=wan, color="#b9d7df", label="LAN" if i == 0 else None)
    axes[1, 0].text(i, wan + lan + 5, f'{wan + lan:.1f}', ha="center")
axes[1, 0].set(xticks=range(3), xticklabels=names, ylabel="总通信量（MiB）", title="相同180秒预算，WAN与LAN同时记账")
axes[1, 0].legend(frameon=False)
for method, name, color in zip([control, winner], names[1:], colors[1:]):
    values = [group(method, "val", a)["macro_f1"]["mean"] for a in [.1, .3, 1.0]]
    axes[1, 1].plot(range(3), values, "o-", color=color, label=name)
axes[1, 1].set(xticks=range(3), xticklabels=["0.1", "0.3", "1.0"], xlabel="Dirichlet α", ylabel="验证 Macro-F1", title="开发集异构度敏感性（种子1/2）")
axes[1, 1].legend(frameon=False)
for ax in axes.flat:
    ax.grid(axis="y", alpha=.15)
fig.suptitle("ghj：继承 zzw / Gemini 底座，减少端边通信", fontsize=16, fontweight="bold")
fig.text(.5, .025, "候选按开发集预定规则选择并冻结；新种子201—205仍复用同一官方测试集，不代表新数据集上的独立验证。\n误差线为总体标准差；每种子重新训练一次，少量重复只支持当前模拟条件下的判断。", ha="center", fontsize=9, color="#475569")
fig.subplots_adjust(left=.085, right=.97, top=.90, bottom=.12, hspace=.38, wspace=.28)
folder = source / "figures"
folder.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(folder / ("端边通信迭代." + ext), dpi=180, bbox_inches="tight", facecolor="white")
print(folder / "端边通信迭代.png")
