"""Plot compute, quality and both links in the 89–100 development cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from plot import load_records, plt
from summarize_study import adjust_sign_tests, compare_records, paired_interaction


SEEDS = list(range(89, 101))
BASE = "aligned_polar"
SPEED = "polar_speed_wan4"
BOTH = "polar_speed_lan4_ef"
RELAY = "polar_speed_relay"
FRAME = "polar_speed_lan4_ef_frame"
LABELS = {
    BASE: "团队强基线",
    "polar_common_wan4": "共同起点，站点内配对",
    SPEED: "共同起点，按速度分批",
    RELAY: "速度分批，下行转发",
    "polar_speed_lan4": "端边双向四位",
    BOTH: "双向四位，误差补发",
    "polar_common_lan4_ef": "误差补发，站点内配对",
    FRAME: "误差补发，等长消息",
}


def summarize(records: list[dict]) -> dict:
    def pair(base: str, candidate: str):
        result = compare_records(records, base, candidate=candidate, seeds=SEEDS, alpha=0.1)
        return result["comparisons"][0]

    contrasts = {m: pair(BASE, m) for m in LABELS if m != BASE}
    cohort = [
        r for r in records if r["method"] in LABELS and r["alpha"] == 0.1
        and r["seed"] in SEEDS and r["status"] == "complete"
    ]
    if any(r["environment"] != cohort[0]["environment"] for r in cohort):
        raise ValueError("The paired cohort must use the same environment")
    keys = ("macro_f1", "lan_mb", "wan_mb", "total_mb", "total_local_steps",
            "cloud_syncs", "worst20_class_f1", "worst20_client_acc", "wall_seconds")
    means = {
        m: {k: mean(r[k] for r in cohort if r["method"] == m) for k in keys}
        for m in LABELS
    }
    # Compare time only if every seed reaches the target. Unobserved
    # crossings stay null, with no extrapolation beyond the last checkpoint.
    milestones = {}
    for method in LABELS:
        runs = sorted((r for r in cohort if r["method"] == method), key=lambda r: r["seed"])
        hits = []
        for run in runs:
            hit = next((p for p in run["curve"] if p["macro_f1"] >= 0.85), None)
            hits.append(hit)
        milestones[method] = {
            "first_085": hits,
            "reached_085": sum(p is not None for p in hits),
            "mean_time_085": mean(p["time_s"] for p in hits) if all(hits) else None,
            "mean_total_mb_085": mean(p["total_mb"] for p in hits) if all(hits) else None,
            "mean_wan_mb_085": mean(p["wan_mb"] for p in hits) if all(hits) else None,
            "final_at_least_090": sum(r["macro_f1"] >= 0.90 for r in runs),
        }
    controls = [
        (SPEED, BOTH), (SPEED, RELAY), (RELAY, BOTH), ("polar_speed_lan4", BOTH),
        ("polar_common_wan4", SPEED), ("polar_common_lan4_ef", BOTH),
        (SPEED, FRAME), (FRAME, BOTH),
    ]
    primary = contrasts[BOTH]
    checks = {
        "gain_at_least_half_point": primary["paired_delta"] >= 0.005,
        "wins_at_least_ten": primary["positive_seeds"] >= 10,
        "positive_lower_bound": primary["paired_t_95_ci"][0] > 0,
        "lower_mean_wan": means[BOTH]["wan_mb"] < means[BASE]["wan_mb"],
        "lower_mean_total": means[BOTH]["total_mb"] < means[BASE]["total_mb"],
    }
    return {
        "seeds": SEEDS, "means": means, "milestones": milestones, "primary_checks": checks,
        "versus_team": contrasts, "controls": [pair(a, b) for a, b in controls],
    }


def sensitivity(records: list[dict], *, include_alpha_one: bool) -> dict:
    from diagnose_pairs import diagnose, training_counts

    alphas = (0.1, 0.3, 1.0) if include_alpha_one else (0.1, 0.3)
    pairs = {
        "primary": (BASE, BOTH),
        "wan_vs_team": (BASE, SPEED),
        "relay_vs_team": (BASE, RELAY),
        "relay_vs_both": (RELAY, BOTH),
        "client_links": (SPEED, BOTH),
        "speed_lan4": ("polar_common_lan4_ef", BOTH),
        "speed_wan4": ("polar_common_wan4", SPEED),
    }
    methods = {m for p in pairs.values() for m in p}
    selected = [r for r in records if r["method"] in methods and r["seed"] in SEEDS
                and r["alpha"] in alphas and r["status"] == "complete"]
    reference = {(r["method"], r["seed"]): r for r in selected if r["alpha"] == 0.1}
    metrics = ("method_kwargs", "environment", "num_params", "total_time_s", "total_local_steps",
               "cloud_syncs", "edge_rounds", "wan_mb", "lan_mb", "total_mb")
    per_sync = ("time_s", "unique_clients", "local_steps_so_far", "server_step_scale",
                "lan_bytes_so_far", "wan_bytes_so_far")
    for run in selected:
        origin = reference[run["method"], run["seed"]]
        cfg = dict(origin["config"])
        cfg["dataset"] = dict(cfg["dataset"], dirichlet_alpha=run["alpha"])
        if run["config"] != cfg or any(run[k] != origin[k] for k in metrics):
            raise ValueError("Only the training partition may change across alpha")
        for a, b in zip(origin["mechanism_trace"], run["mechanism_trace"], strict=True):
            if any(a[k] != b[k] for k in per_sync):
                raise ValueError("Schedule or bill changed across alpha")

    results = {}
    for alpha in alphas:
        results[alpha] = {
            label: compare_records(
                selected, base, candidate=candidate, seeds=SEEDS, alpha=alpha
            )["comparisons"][0]
            for label, (base, candidate) in pairs.items()
        }
        # Reconstruct training class counts only after the runs. The scheduler
        # and the models never receive this cross-client information.
        baseline = [r for r in selected if r["alpha"] == alpha and r["method"] == BASE]
        counts = np.stack([training_counts(r["config"], r["seed"]) for r in baseline])
        sizes = counts.sum(axis=2)
        weights = [diagnose(r) for r in baseline]
        results[alpha]["partition"] = {
            "largest_class_share": float(np.mean(counts.max(axis=2) / sizes)),
            "mean_classes_present": float(np.mean((counts > 0).sum(axis=2))),
            "sample_count_cv": float(np.mean(sizes.std(axis=1) / sizes.mean(axis=1))),
            "baseline_client_weight_tv": mean(w["client_tv"] for w in weights),
            "baseline_class_weight_tv": mean(w["class_tv"] for w in weights),
        }
    if include_alpha_one:
        adjust_sign_tests([results[a]["primary"] for a in alphas[1:]])
    else:
        # Only one of the two planned conditions was run. Keep the original
        # family size for the conservative Bonferroni bound.
        primary = results[0.3]["primary"]
        p = primary["two_sided_sign_p"]
        primary["bonferroni_two_planned_p"] = None if p is None else min(1.0, 2 * p)
    for alpha in alphas[1:]:
        for contrast in ("primary", "speed_lan4", "speed_wan4"):
            results[alpha][f"{contrast}_change_from_01"] = paired_interaction(
                results[0.1][contrast], results[alpha][contrast]
            )
    return results


def draw(data: dict, output: Path):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    fig = plt.figure(figsize=(15.6, 8.7), facecolor="white")
    ink, muted, blue, teal = "#172F48", "#456277", "#B5D9E8", "#006F63"
    rows = list(LABELS)
    y = np.array([8.0, 7, 6, 5, 4, 3, 1.4, .4])
    score_ax = fig.add_axes([.315, .18, .252, .605])
    cost_ax = fig.add_axes([.623, .18, .23, .605])

    def text(x, y, label, size=12, color=ink, bold=False, align="left"):
        fig.text(x, y, label, ha=align, va="center", fontsize=size, color=color,
                 fontweight="bold" if bold else "normal")

    text(.037, .94, "每种方案的分类效果与通信量", 23, ink, True)
    text(.038, .88, "Fashion-MNIST    /    α = 0.1    /    180 模拟秒    /    开放验证集    /    种子 89–100", 12, muted)
    text(.037, .818, "方法", 13, muted, True)
    text(.26, .818, "Macro-F1", 13, muted, True, "center")
    text(.441, .818, "比强基线高多少（百分点）", 13, muted, True, "center")
    text(.736, .818, "通信量（MiB）", 13, muted, True, "center")
    text(.914, .818, "WAN / 总量", 13, muted, True, "center")
    for ax in (score_ax, cost_ax):
        ax.set_ylim(-.3, 8.7)
        ax.axhline(2.2, lw=.9, color="#D2DFE7")
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=6, colors=muted, labelsize=10.5)
        ax.grid(axis="x", color="#E2EBF0")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    score_ax.axvline(0, color=muted, lw=1)
    score_ax.set_xlim(left=min(-.08, min(100*r["paired_t_95_ci"][0]-.1 for r in data["versus_team"].values())),
                      right=max(100*r["paired_t_95_ci"][1] for r in data["versus_team"].values())+.15)
    for position, method in zip(y, rows, strict=True):
        info = data["means"][method]
        focus = method == BOTH
        color = teal if focus else ink
        fy = .18 + (position+.3) / 9 * .605
        text(.037, fy, LABELS[method], 12.5, color, focus)
        text(.26, fy, f"{info['macro_f1']:.5f}", 13, color, focus, "center")
        if method != BASE:
            result = data["versus_team"][method]
            lo, hi = np.array(result["paired_t_95_ci"]) * 100
            score_ax.plot([lo, hi], [position, position], color=color, lw=2.3, solid_capstyle="round")
            score_ax.scatter(100*result["paired_delta"], position, s=67, color=color, zorder=3)
        else:
            score_ax.scatter(0, position, s=42, color=muted)
        cost_ax.barh(position, info["wan_mb"], color=teal, height=.47)
        cost_ax.barh(position, info["lan_mb"], left=info["wan_mb"], color=blue, height=.47)
        text(.914, fy, f"{info['wan_mb']:.1f} / {info['total_mb']:.1f}", 12, color, focus, "center")
    text(.038, .091, "点表示逐种子平均增幅，线表示配对 t 区间（95%）。深绿为广域网，浅蓝为端边通信。", 11.5, muted)
    text(.038, .047, "绿色行是预先指定的节流候选。分隔线下两行用于检查排班和消息长度的影响。各组共用同一批验证图像。", 11.5, muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr55_*.jsonl")
    parser.add_argument("--output", type=Path, default=Path("results/zzr55_cost.png"))
    parser.add_argument("--summary", type=Path, default=Path("results/zzr55_cost.json"))
    parser.add_argument("--sensitivity", nargs="?", const="all", choices=("0.3", "all"),
                        help="Check alpha=0.3 only, or require both 0.3 and 1.0 with 'all'")
    args = parser.parse_args()
    rows = [r for p in sorted(Path("results").glob(args.pattern)) for r in load_records(p)]
    data = summarize(rows)
    if args.sensitivity:
        data["sensitivity"] = sensitivity(rows, include_alpha_one=args.sensitivity == "all")
    draw(data, args.output)
    args.summary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
