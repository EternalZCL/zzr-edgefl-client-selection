"""Plot completed ghj development and frozen test comparisons in Chinese."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

source = ROOT / "results/ghj_iteration_tail"
summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
plan = json.loads((ROOT / "configs/ghj_stability_selection.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False})
methods = ["fedavg", "combined", plan["method"]]
names = ["FedAvg", "原融合方案", "本轮冻结方案"]
colors = ["#94a3b8", "#167d9a", "#dc7c32"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
for i, method in enumerate(methods):
    for j, split in enumerate(["val", "test"]):
        group = next(r for r in summary["groups"] if r["split"] == split and r["alpha"] == .1 and r["method"] == method)
        metric = group["macro_f1"]
        axes[0].errorbar(j + (i-1)*.18, metric["mean"], yerr=metric["population_sd"], fmt="o", color=colors[i], capsize=4, label=names[i] if j==0 else None)
    means = [next(r for r in summary["groups"] if r["split"] == "val" and r["alpha"] == a and r["method"] == method)["macro_f1"]["mean"] for a in [.1,.3,1.0]]
    axes[1].plot(range(3), means, "o-", color=colors[i], label=names[i])
    test = next(r for r in summary["groups"] if r["split"] == "test" and r["method"] == method)
    axes[2].scatter(test["wan_mb"]["mean"], test["macro_f1"]["mean"], s=75, color=colors[i], label=names[i])
    axes[2].annotate(names[i], (test["wan_mb"]["mean"], test["macro_f1"]["mean"]), xytext=(0,10 if i!=1 else -18),textcoords="offset points", ha="center", fontsize=9)
axes[0].set(xticks=[0,1],xticklabels=["开发验证（2种子）","冻结测试（3种子）"],ylabel="Macro-F1",title="主条件质量与种子波动",ylim=(.45,.90))
axes[1].set(xticks=range(3),xticklabels=["0.1","0.3","1.0"],xlabel="Dirichlet α",ylabel="开发 Macro-F1",title="不同数据异构度",ylim=(.45,.90))
axes[2].set(xlabel="测试 WAN 流量（MB）",ylabel="测试 Macro-F1",title="相同180秒预算的质量与通信",xlim=(10,120),ylim=(.45,.90))
for ax in axes:
    ax.grid(axis="y",alpha=.15)
fig.suptitle("ghj：继承 Gemini 底座的融合稳定性迭代",fontsize=15,fontweight="bold")
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=3,loc="lower center",bbox_to_anchor=(.5,.045),frameon=False)
fig.text(.5,.015,"开发仅使用 val；冻结后测试 alpha=0.1、种子101/102/103。误差线为种子总体标准差，少量种子不支持显著性结论。",ha="center",fontsize=9,color="#475569")
fig.subplots_adjust(left=.06,right=.98,top=.82,bottom=.24,wspace=.28)
folder=source/"figures";folder.mkdir(exist_ok=True)
for ext in ["png","pdf"]:
    fig.savefig(folder/("融合稳定性迭代."+ext),dpi=180,bbox_inches="tight",facecolor="white")
print(folder / "融合稳定性迭代.png")
