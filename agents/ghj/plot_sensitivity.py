"""Plot verified supplementary results from an isolated matplotlib tool environment."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "agents/ghj/sensitivity"
data = json.loads((OUTPUT / "results.json").read_text(encoding="utf-8"))
if data["status"] != "complete" or data["artifact_checksums_verified"] != 60:
    raise ValueError("Generate and verify the complete supplementary report first.")
conditions = ["divergent_clients_slow", "divergent_clients_fast", "dirichlet_0.3", "speed_1_2_4"]
labels = ["Divergent users\nslower", "Divergent users\nfaster", "Label skew\nDirichlet(0.3)", "Time multipliers\n1 / 2 / 4"]
methods = ["configs/baselines/presets/uniform.json", "configs/baselines/presets/scaffold-1.json",
           "agents/ghj/configs/candidates/coverage-1-0.2.json"]
names = ["Uniform", "SCAFFOLD", "Frozen coverage candidate"]
colors = ["#9DA8B4", "#217A99", "#DE8639"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.15, 1]})
x = np.arange(4)
for i, method in enumerate(methods):
    selected = [next(g for g in data["groups"] if g["condition"] == c and g["config"] == method) for c in conditions]
    axes[0].errorbar(x + (i - 1) * .18, [g["mean"] for g in selected],
                    yerr=[g["sd"] for g in selected], color=colors[i], label=names[i],
                    fmt="o", markersize=6, capsize=4, linewidth=1.4)
axes[0].set(xticks=x, xticklabels=labels, ylim=(.80, .91), ylabel="Client-mean Macro-F1",
            title="All four sensitivity conditions")
axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=1, frameon=False)
for i, baseline in enumerate(methods[:2]):
    selected = [next(p for p in data["paired_comparisons"] if p["condition"] == c and p["baseline"] == baseline) for c in conditions]
    offset = (i - .5) * .20
    axes[1].errorbar(x + offset, [p["mean"] for p in selected], yerr=[p["sd"] for p in selected],
                     fmt="o", color=colors[i], capsize=4, linewidth=1.4, label="Candidate - " + names[i])
    for j, comparison in enumerate(selected):
        axes[1].scatter(j + offset + np.linspace(-.035, .035, 5), comparison["differences"],
                        s=14, alpha=.45, color=colors[i])
axes[1].axhline(0, color="#55616F", linewidth=1, linestyle="--")
axes[1].set(xticks=x, xticklabels=labels, ylabel="Paired Macro-F1 difference",
            title="Candidate differences, with every seed shown")
axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.2), frameon=False)
for axis in axes:
    axis.set_axisbelow(True)
    axis.yaxis.grid(alpha=.18)
fig.suptitle("Post-core exploratory sensitivity: frozen methods, 60 full-budget runs", fontsize=15, fontweight="bold", y=.99)
fig.text(.5, .025, "n = 5 per group; error bars are sample SD. Same HAPT test windows and seeds reused; no independent confirmation claim.",
         ha="center", fontsize=9, color="#4F5863")
fig.subplots_adjust(top=.86, bottom=.31, left=.065, right=.985, wspace=.27)
for suffix in ("png", "svg", "pdf"):
    fig.savefig(OUTPUT / ("sensitivity-overview." + suffix), dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.2)
svg = OUTPUT / "sensitivity-overview.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
plt.close(fig)
print(OUTPUT / "sensitivity-overview.png")
