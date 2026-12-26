"""Summarize paired development results and audit matched computation and communication."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from scipy.stats import binomtest, t


def direction_diagnostics(pairs: list[tuple[dict, dict]]) -> dict:
    """Describe the transform and compare a fixed early checkpoint with the full baseline."""
    traces = [r["mechanism_trace"] for _, r in pairs]
    points = [p for trace in traces for p in trace]
    stats = {
        "syncs": len(points),
        "mean_top_energy_before": statistics.mean(p["top_energy_before"] for p in points),
        "mean_top_energy_after": statistics.mean(p["top_energy_after"] for p in points),
        "max_norm_ratio_error": max(abs(p["direction_norm_ratio"] - 1) for p in points),
    }
    if not all("matrix_wall_s" in p for p in points):
        return stats

    # Charge even the transforms *after* the earlier checkpoint to this
    # sensitivity check. The shared clock and the training path stay intact.
    elapsed = [sum(p["matrix_wall_s"] for p in trace) for trace in traces]
    times = []
    differences = []
    for baseline, candidate in pairs:
        cutoff = candidate["time_budget_s"] - candidate["config"]["training"]["eval_interval_s"]
        sync = next(p for p in candidate["mechanism_trace"] if p["time_s"] + 1e-9 >= cutoff)
        point = next(p for p in candidate["curve"] if p["time_s"] == round(sync["time_s"], 2))
        times.append(sync["time_s"])
        differences.append(point["macro_f1"] - baseline["macro_f1"])
    stats.update(
        mean_matrix_wall_s=statistics.mean(elapsed),
        mean_wall_ms_per_sync=1000 * sum(elapsed) / len(points),
        early_candidate_times_s=times,
        early_vs_full_deltas=differences,
        early_vs_full_mean=statistics.mean(differences),
        early_vs_full_wins=sum(d > 0 for d in differences),
        max_early_time_plus_all_transforms_s=max(t + s for t, s in zip(times, elapsed)),
    )
    return stats


def summarize(
    pattern: str, baseline_method: str = "combined", *,
    seeds: list[int] | None = None, candidate: str | None = None, alpha: float | None = None,
) -> dict:
    records = [
        json.loads(line)
        for path in sorted(Path("results").glob(pattern))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    records = [
        r for r in records
        if (seeds is None or r["seed"] in seeds)
        and (alpha is None or r["alpha"] == alpha)
        and (candidate is None or r["method"] in (candidate, baseline_method))
    ]
    complete = [r for r in records if r["status"] == "complete"]
    indexed = {(r["alpha"], r["method"], r["seed"]): r for r in complete}
    if len(indexed) != len(complete):
        raise ValueError("Duplicate method/alpha/seed runs: choose a single campaign before summarizing")
    if candidate is not None and seeds is not None and alpha is not None:
        for seed in seeds:
            for method in (baseline_method, candidate):
                if (alpha, method, seed) not in indexed:
                    raise ValueError(f"Missing completed run: alpha={alpha}, method={method}, seed={seed}")
    for r in complete:
        if r["split"] != "val" or r["total_time_s"] > r["time_budget_s"] + 1e-6:
            raise ValueError("Unexpected evaluation split or exceeded budget")
    comparisons = []
    accounting_fields = [
        "total_time_s", "compute_time_s", "lan_comm_time_s", "wan_comm_time_s",
        "total_local_steps", "cloud_syncs", "edge_rounds", "wan_mb", "lan_mb", "total_mb",
    ]
    trace_fields = [
        "cloud_sync", "time_s", "unique_clients", "delta_norm",
        "velocity_norm", "delta_velocity_cosine",
    ]
    settings = sorted({
        (r["alpha"], r["method"]) for r in complete if r["method"] != baseline_method
    })
    for alpha, method in settings:
        pairs = [
            (indexed[alpha, baseline_method, r["seed"]], r)
            for r in complete
            if r["alpha"] == alpha and r["method"] == method
            and (alpha, baseline_method, r["seed"]) in indexed
        ]
        pairs.sort(key=lambda pair: pair[0]["seed"])
        if any(b["config"] != r["config"] or b["num_params"] != r["num_params"] for b, r in pairs):
            raise ValueError(f"Shared configuration or model size differs for {method}")
        new_seeds = [(b, r) for b, r in pairs if r["seed"] not in (1, 2)]
        for group, selected in [("all_paired", pairs), ("new_development_seeds", new_seeds)]:
            if not selected:
                continue
            differences = [r["macro_f1"] - b["macro_f1"] for b, r in selected]
            n = len(differences)
            mean = statistics.mean(differences)
            wins = sum(d > 0 for d in differences)
            nonzero = sum(d != 0 for d in differences)
            radius = (
                float(t.ppf(0.975, n - 1)) * statistics.stdev(differences) / n**0.5
                if n > 1 else None
            )
            result = {
                "alpha": alpha,
                "baseline_method": baseline_method,
                "method": method,
                "group": group,
                "seeds": sorted(r["seed"] for _, r in selected),
                "baseline_f1": statistics.mean(b["macro_f1"] for b, _ in selected),
                "candidate_f1": statistics.mean(r["macro_f1"] for _, r in selected),
                "paired_delta": mean,
                "paired_deltas": differences,
                "paired_delta_without_best": (
                    statistics.mean(sorted(differences)[:-1]) if n > 1 else None
                ),
                "positive_seeds": wins,
                "tied_seeds": n - nonzero,
                "paired_median": statistics.median(differences),
                "two_sided_sign_p": binomtest(wins, nonzero).pvalue if nonzero else None,
                "paired_t_95_ci": [mean-radius, mean+radius] if radius is not None else None,
                "baseline_worst20": statistics.mean(b["worst20_client_acc"] for b, _ in selected),
                "candidate_worst20": statistics.mean(r["worst20_client_acc"] for _, r in selected),
                "baseline_wan_mb": statistics.mean(b["wan_mb"] for b, _ in selected),
                "candidate_wan_mb": statistics.mean(r["wan_mb"] for _, r in selected),
                "baseline_local_steps": statistics.mean(b["total_local_steps"] for b, _ in selected),
                "candidate_local_steps": statistics.mean(r["total_local_steps"] for _, r in selected),
            }
            for key in ("total_mb", "cloud_syncs", "worst20_class_f1", "total_time_s"):
                result[f"baseline_{key}"] = statistics.mean(b[key] for b, _ in selected)
                result[f"candidate_{key}"] = statistics.mean(r[key] for _, r in selected)
            if all(r["method_kwargs"].get("matrix_mode") for _, r in selected):
                result["direction_diagnostics"] = direction_diagnostics(selected)
            matched_schedule = (baseline_method, method) in {
                ("aligned_polar", "polar_up4_frame"),
                ("aligned_polar", "polar_wan4_frame"),
                ("compact_aligned", "compact_flexible"),
                ("compact_aligned", "aligned_mass"),
                ("compact_aligned", "aligned_raw_anchor"),
                ("compact_aligned", "aligned_nesterov"),
                ("compact_aligned", "aligned_polar"),
                ("compact_aligned", "aligned_root"),
                ("aligned_root", "aligned_polar"),
                ("aligned_raw_anchor", "aligned_polar"),
                ("short_compact_cycle", "cycle_polar"),
                ("short_compact_cycle", "cycle_mass"),
            }
            if matched_schedule or (baseline_method, method) in {
                ("combined_short", "combined_short_decay"),
                ("combined_short_unnormalized", "combined_short_decay"),
                ("short_cycle", "short_deferred"),
                ("short_cycle", "short_rounded_cycle"),
            }:
                for base, candidate in selected:
                    if any(base[key] != candidate[key] for key in accounting_fields):
                        raise ValueError(f"Accounting mismatch for {method} seed {base['seed']}")
                result["accounting_matches"] = True
                if matched_schedule:
                    for base, variant in selected:
                        fields = ("cloud_sync", "time_s", "unique_clients", "local_steps_so_far",
                                  "lan_bytes_so_far", "wan_bytes_so_far", "server_step_scale")
                        for a, b in zip(base["mechanism_trace"], variant["mechanism_trace"], strict=True):
                            if any(a[k] != b[k] for k in fields):
                                raise ValueError(f"Different schedule costs at sync {a['cloud_sync']}")
                    result["per_sync_accounting_matches"] = True
                baseline_variation = []
                candidate_variation = []
                for base, candidate in selected:
                    cutoff = 0.75 * base["time_budget_s"]
                    for record, variations in (
                        (base, baseline_variation), (candidate, candidate_variation)
                    ):
                        scores = [
                            point["macro_f1"] for point in record["curve"]
                            if point["time_s"] >= cutoff
                        ]
                        variations.append(statistics.pstdev(scores))
                result["posthoc_last_quarter_curve_std"] = {
                    "baseline_mean": statistics.mean(baseline_variation),
                    "candidate_mean": statistics.mean(candidate_variation),
                    "lower_variation_seeds": sum(
                        c < b for b, c in zip(baseline_variation, candidate_variation)
                    ),
                }
            if (baseline_method, method) in {
                ("short_deferred", "short_parallel"),
                ("short_rounded_cycle", "short_compact_cycle"),
                ("polar_up4_frame", "polar_up4"),
                ("polar_wan4_frame", "polar_wan4"),
            }:
                # Under the same anchor, check alignment before either run starts decay.
                same_fields = [
                    "cloud_sync", "local_steps_so_far", "unique_clients", "delta_norm",
                    "velocity_norm", "delta_velocity_cosine",
                ]
                if baseline_method == "short_deferred":
                    same_fields.extend(["lan_bytes_so_far", "wan_bytes_so_far"])
                if baseline_method in ("polar_up4_frame", "polar_wan4_frame"):
                    same_fields.extend(["lan_bytes_so_far", "top_energy_before", "top_energy_after",
                                        "direction_norm_ratio"])
                prefix_lengths = []
                for base, candidate in selected:
                    prefix = 0
                    for b, c in zip(base["mechanism_trace"], candidate["mechanism_trace"]):
                        if min(b["server_step_scale"], c["server_step_scale"]) < 1:
                            break
                        for key in same_fields:
                            if b[key] != c[key]:
                                raise ValueError(f"Different initial {key} at sync {b['cloud_sync']}")
                        prefix += 1
                    if not prefix:
                        raise ValueError("No pre-decay syncs available for trajectory comparison")
                    prefix_lengths.append(prefix)
                result["matched_pre_decay_syncs"] = prefix_lengths
            if method == "combined_tail_average" and baseline_method == "combined":
                for base, candidate in selected:
                    assert base["config"] == candidate["config"]
                    assert all(base[key] == candidate[key] for key in accounting_fields)
                    assert len(base["mechanism_trace"]) == len(candidate["mechanism_trace"])
                    assert all(
                        all(b[key] == c[key] for key in trace_fields)
                        for b, c in zip(base["mechanism_trace"], candidate["mechanism_trace"])
                    )
                result["accounting_and_training_diagnostics_match"] = True
            comparisons.append(result)
    return {
        "complete_runs": len(complete),
        "failed_runs": [r for r in records if r["status"] != "complete"],
        "phase_counts": dict(Counter(r["phase"] for r in complete)),
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_stability*.jsonl", help="Input glob within results/")
    parser.add_argument("--baseline", default="combined")
    parser.add_argument("--candidate", help="Restrict to a single paired comparison")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--seeds", help="Comma-separated seed numbers for a fixed cohort")
    parser.add_argument("--output", default="results/zzr_stability_summary.json")
    args = parser.parse_args()
    result = summarize(
        args.pattern, args.baseline, candidate=args.candidate, alpha=args.alpha,
        seeds=[int(s) for s in args.seeds.split(",")] if args.seeds else None,
    )
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
