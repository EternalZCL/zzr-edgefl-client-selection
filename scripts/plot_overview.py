"""Compare reported validation cohorts. Offline only. No cross-machine pairing."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess

from scipy.stats import t

from plot import load_records, plt
from summarize_study import compare_records


ROOT = Path(__file__).resolve().parents[1]
PEER_COMMIT = "f764aa05dd820ab6fe52b4bde0040719b1a559b0"
BASE = "aligned_polar"
SPEED = "polar_speed_wan4"
LOW = "polar_speed_lan4_ef"
DIRECT = "direct_pipeline_ema16"
SYNC = "edge_dual_sync"
BUFFER = "edge_dual_ema16"


def peer_rows() -> list[dict]:
    contents = subprocess.check_output(
        ["git", "show", f"{PEER_COMMIT}:docs/validation.csv"], cwd=ROOT, encoding="utf-8"
    )
    data = list(csv.DictReader(io.StringIO(contents)))
    if len(data) != 120 or len({(r["study"], r["method"], r["seed"]) for r in data}) != 120:
        raise ValueError("Expected 120 distinct records from the pinned zzw validation table")
    return data


def build_comparisons(records: list[dict], peer: list[dict]) -> list[dict]:
    def local(label, base, candidate, first=89, last=100, alpha=0.1):
        comparison = compare_records(
            records, base, candidate=candidate, seeds=list(range(first, last + 1)), alpha=alpha
        )["comparisons"][0]
        keys = ("seeds", "baseline_f1", "candidate_f1", "paired_delta", "paired_t_95_ci", "positive_seeds")
        return dict(label=label, study=f"zzr alpha={alpha}", baseline=base, candidate=candidate,
                    **{k: comparison[k] for k in keys})

    def other(label, study, base):
        seeds = list(range(457, 465 if study in ("weak", "work") else 461))

        def series(method):
            group = sorted((r for r in peer if r["study"] == study and r["method"] == method),
                           key=lambda r: int(r["seed"]))
            if [int(r["seed"]) for r in group] != seeds:
                raise ValueError(f"Unpaired {study}/{method}")
            return group

        before, after = series(base), series(BUFFER)
        pairs = list(zip(before, after, strict=True))
        if study == "work" and any(
            a["steps"] != "6912" or b["steps"] != "6912"
            or a["wan_mib"] != b["wan_mib"] or a["total_mib"] != b["total_mib"]
            for a, b in pairs
        ):
            raise ValueError("Work or traffic mismatch in the fixed-work comparison")
        differences = [float(b["macro_f1"]) - float(a["macro_f1"]) for a, b in pairs]
        avg, n = mean(differences), len(differences)
        radius = t.ppf(0.975, n - 1) * stdev(differences) / n**0.5
        return {
            "label": label, "study": f"zzw {study}", "baseline": base, "candidate": BUFFER,
            "seeds": seeds, "baseline_f1": mean(float(r["macro_f1"]) for r in before),
            "candidate_f1": mean(float(r["macro_f1"]) for r in after),
            "paired_delta": avg, "paired_t_95_ci": [avg - radius, avg + radius],
            "positive_seeds": sum(d > 0 for d in differences),
        }

    return [
        local("团队强基线 → 速度组合", BASE, SPEED, first=77),
        local("只把站内配对改为按速度分批", "polar_common_wan4", SPEED, first=77),
        local("固定步数与流量，改聚合和编码", BASE, "polar_common_wan4_frame", 77, 88),
        local("团队强基线 → 节流版，强偏斜", BASE, LOW),
        local("团队强基线 → 节流版，中等偏斜", BASE, LOW, alpha=0.3),
        other("弱网，流水直连 → 两站缓冲", "weak", DIRECT),
        other("弱网，四站同步 → 两站缓冲", "weak", SYNC),
        other("等训练量，四站同步 → 两站缓冲", "work", SYNC),
        other("总量限 32 MiB，直连 → 两站缓冲", "cap", DIRECT),
        other("默认网速，直连 → 两站缓冲", "fast", DIRECT),
    ]


def draw(rows: list[dict], path: Path):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    fig = plt.figure(figsize=(15.8, 10.0), facecolor="white")
    ink, muted, teal, orange = "#142F48", "#486379", "#006A63", "#A04A21"

    def text(x, y, value, size=13, color=ink, bold=False, center=False):
        fig.text(x, y, value, fontsize=size, color=color, va="center",
                 ha="center" if center else "left", fontweight="bold" if bold else "normal")

    text(.035, .951, "哪些改动提高了分类得分？", 23, ink, True)
    text(.036, .902, "Fashion-MNIST  |  24 台终端与 4 个站点  |  开放验证集  |  除等训练量一行外，均限 180 模拟秒", 12, muted)
    for x, label in [(.035, "对照条件和改动"), (.389, "Macro-F1（前 → 后）"), (.526, "胜出"),
                     (.633, "均差"), (.833, "分数变化与 95% 区间（百分点）")]:
        text(x, .846, label, 12, muted, True, x != .035)
    text(.035, .791, "同步训练   /   本机 CPU，5/10 Mbps", 14.5, teal, True)
    text(.035, .464, "两站缓冲   /   zzw 的 GPU 记录，弱网为 1/2 Mbps", 14.5, teal, True)
    heights = [.733, .680, .627, .574, .521, .406, .353, .300, .247, .194]
    ax = fig.add_axes([.703, .164, .265, .607])
    ax.set_xlim(-2.2, 3.15)
    ax.set_ylim(.164, .771)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=11, pad=5, colors=muted)
    ax.set_xticks([-2, -1, 0, 1, 2, 3])
    ax.grid(axis="x", color="#DFE9EE")
    ax.axvline(0, color="#8399A9", lw=1.2)
    for y, r in zip(heights, rows, strict=True):
        effect = r["paired_delta"] * 100
        lo, hi = (100 * v for v in r["paired_t_95_ci"])
        color = muted if lo <= 0 <= hi else (teal if effect > 0 else orange)
        text(.035, y, r["label"], 12.8)
        text(.389, y, f"{r['baseline_f1']:.4f} → {r['candidate_f1']:.4f}", 13, center=True)
        text(.526, y, f"{r['positive_seeds']}/{len(r['seeds'])}", 13, center=True)
        text(.633, y, f"{effect:+.3f}", 13, color, True, True)
        ax.plot([lo, hi], [y, y], color=color, lw=2.3, solid_capstyle="round")
        ax.scatter(effect, y, color=color, s=60, zorder=3)
    text(.035, .087, "每行在相同种子、机器和场景内配对。点是平均变化，横线是配对 t 区间，灰色表示区间跨过零。", 11.7, muted)
    text(.035, .045, "上组使用开发种子 77–100 或其中 12 个，下组使用 457–464 或前 4 个。两组训练环境和时钟不同，各行不能相加或跨组排名。", 11.7, muted)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/validation-overview.png"))
    parser.add_argument("--summary", type=Path, default=Path("results/validation-overview.json"))
    args = parser.parse_args()
    rows = [r for path in sorted((ROOT / "results").glob("zzr55_*.jsonl")) for r in load_records(path)]
    overview = build_comparisons(rows, peer_rows())
    draw(overview, args.output)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(overview, ensure_ascii=False, indent=2), encoding="utf-8")
