"""Export compact validation results and reproduce the final comparison offline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import ttest_rel

from plot import load_records, plt


ROOT = Path(__file__).resolve().parents[1]
BASE, RELAY = "aligned_polar", "polar_speed_relay"
LOW, SPEED = "polar_speed_lan4_ef", "polar_speed_wan4"
SEEDS = list(range(89, 101))
FIELDS = (
    "role", "phase", "alpha", "method", "seed", "macro_f1", "accuracy",
    "worst20_class_f1", "worst20_client_acc", "total_time_s", "time_budget_s",
    "total_local_steps", "cloud_syncs", "edge_rounds", "lan_mb", "wan_mb", "total_mb",
    "compute_time_s", "lan_comm_time_s", "wan_comm_time_s", "wall_seconds", "loss",
    "time_to_75_s", "split", "status", "source_commit",
)


def export(path: Path) -> None:
    """Limit the published table to endpoint measurements and run identifiers."""
    rows = []
    for role, pattern in (("study", "zzr55_*.jsonl"), ("verification", "verify55_*.jsonl")):
        for log in sorted((ROOT / "results").glob(pattern)):
            for run in load_records(log):
                if run["config"]["dataset"]["train_samples"] != 55000:
                    raise ValueError(f"Different training pool in {log.name}")
                rows.append(dict(role=role, **{k: run[k] for k in FIELDS[1:]}))
    validate(rows)
    rows.sort(key=lambda r: (r["role"], r["alpha"], r["seed"], r["method"]))
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(rows: list[dict]) -> None:
    keys = {"study": set(), "verification": set()}
    for r in rows:
        if r["split"] != "val" or r["status"] != "complete" or not (
            0 < float(r["total_time_s"]) <= float(r["time_budget_s"]) == 180
        ):
            raise ValueError(f"Unexpected split, status or budget for {r['method']}")
        key = (float(r["alpha"]), r["method"], int(r["seed"]))
        group = keys[r["role"]]
        if key in group:
            raise ValueError(f"Duplicate {r['role']} row: {key}")
        group.add(key)
    if len(keys["study"]) != 380 or len(keys["verification"]) != 8:
        raise ValueError("Expected 380 study runs and 8 verification runs in this release")
    if not keys["verification"] <= keys["study"]:
        raise ValueError("Verification run without an original")


def compare(rows: list[dict], alpha: float) -> dict:
    group = [r for r in rows if r["role"] == "study" and float(r["alpha"]) == alpha
             and int(r["seed"]) in SEEDS]
    scores = {}
    print(f"alpha={alpha}   mean Macro-F1 / WAN MiB / total MiB / local steps")
    for method in sorted({r["method"] for r in group}):
        runs = sorted((r for r in group if r["method"] == method), key=lambda r: int(r["seed"]))
        if [int(r["seed"]) for r in runs] != SEEDS:
            raise ValueError(f"Unpaired results for {method}")
        scores[method] = np.array([float(r["macro_f1"]) for r in runs])
        costs = [mean(float(r[k]) for r in runs) for k in ("wan_mb", "total_mb", "total_local_steps")]
        print(f"  {method:30} {scores[method].mean():.6f}", *(f"{v:.3f}" for v in costs))
    print("Highest mean:", max(scores, key=lambda m: scores[m].mean()))
    differences = {}
    for ref in (BASE, SPEED, LOW):
        delta = differences[ref] = (scores[RELAY] - scores[ref]) * 100
        lo, hi = ttest_rel(scores[RELAY], scores[ref]).confidence_interval()
        print(f"  {RELAY} vs {ref}: {delta.mean():+.3f} pp, 95% CI "
              f"[{lo*100:+.3f}, {hi*100:+.3f}], wins {(delta > 0).sum()}/{len(delta)}")
    return differences


def draw(deltas: dict, output: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    ink, muted, green, orange = "#112F47", "#47657C", "#007467", "#B85119"
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.2), sharex=True, sharey="row")
    fig.subplots_adjust(left=.088, right=.965, top=.747, bottom=.166, hspace=.53, wspace=.13)
    fig.text(.038, .918, "下行转发版能稳定提高分数吗？",
             color=ink, fontsize=21, weight="bold")
    fig.text(.04, .854, "每根柱表示下行转发版减去同种子对照的 Macro-F1（百分点）。"
             "绿色为提高，橙色为降低。两行使用不同纵轴。", fontsize=12, color=muted)
    for col, (alpha, label) in enumerate(((0.1, "类别分布更不均匀"), (0.3, "类别分布较均匀"))):
        for row, (reference, name) in enumerate(((BASE, "团队强基线"), (LOW, "节流版"))):
            ax = axes[row, col]
            d = deltas[alpha][reference]
            if row == 0:
                ax.text(.5, 1.27, f"{label}   α = {alpha}", transform=ax.transAxes, ha="center",
                        color=ink, fontsize=14, weight="bold")
            ax.set_title(f"对比{name}", loc="left", color=ink, fontsize=12, pad=9)
            ax.set_title(f"均差 {d.mean():+.3f}    胜出 {(d > 0).sum()}/{len(d)}", loc="right",
                         color=green, fontsize=12, weight="bold", pad=9)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE8EC")
            ax.bar(SEEDS, d, width=.61, color=[green if x > 0 else orange for x in d])
            ax.axhline(0, color="#8499AB", lw=1)
            ax.spines[:].set_visible(False)
            ax.set_xticks(SEEDS)
            ax.set_yticks([0, 1, 2, 3, 4] if row == 0 else [-.4, -.2, 0, .2, .4, .6])
            ax.tick_params(length=0, colors=muted, labelsize=10, pad=6, labelleft=True)
            ax.set_xlim(88.4, 100.6)
    fig.text(.04, .057, "横轴为开发种子 89–100。两列使用相同的 12 个种子。"
             "Fashion-MNIST 开放验证集，180 模拟秒，默认网络。", color=muted, fontsize=11.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "docs/zzr-validation.csv")
    parser.add_argument("--export", action="store_true", help="Build the CSV from local development logs first")
    parser.add_argument("--output", type=Path, default=ROOT / "results/zzr-final.png")
    args = parser.parse_args()
    if args.export:
        export(args.csv)
    with args.csv.open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    validate(records)
    draw({a: compare(records, a) for a in (0.1, 0.3)}, args.output)
