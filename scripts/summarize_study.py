"""Summarize paired development results and audit matched computation and communication."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from scipy.stats import binomtest, t


def time_mean_f1(record: dict) -> float:
    """Trapezoids between checkpoints, then hold the last model until the deadline."""
    points = record["curve"]
    budget = record["time_budget_s"]
    area = sum(
        (b["time_s"] - a["time_s"]) * (a["macro_f1"] + b["macro_f1"]) / 2
        for a, b in zip(points, points[1:])
    )
    return (area + (budget - points[-1]["time_s"]) * points[-1]["macro_f1"]) / budget


def convergence(records: list[dict], targets=(0.75, 0.85, 0.88, 0.89)) -> dict:
    """Score the model actually available between updates, including time after training stops."""
    time_means = []
    seconds_above = {target: [] for target in targets}
    for row in records:
        curve = row["curve"]
        budget = row["time_budget_s"]
        ends = [p["time_s"] for p in curve[1:]] + [budget]
        intervals = [(p["macro_f1"], end - p["time_s"]) for p, end in zip(curve, ends)]
        time_means.append(sum(f1 * duration for f1, duration in intervals) / budget)
        for target in targets:
            seconds_above[target].append(sum(duration for f1, duration in intervals if f1 >= target))

    def summarize_hits(points: list[dict]) -> dict:
        return {
            "count": len(points),
            **{
                name: statistics.mean(p[name] for p in points) if points else None
                for name in ("time_s", "wan_mb", "total_mb")
            },
        }

    thresholds = {}
    for target in targets:
        first_hits, stable_hits = [], []
        stable_times = []
        drops = 0
        for row in records:
            curve = row["curve"]
            drops += sum(a["macro_f1"] >= target > b["macro_f1"] for a, b in zip(curve, curve[1:]))
            stable_times.append(None)
            first = next((p for p in curve if p["macro_f1"] >= target), None)
            if first is None:
                continue
            first_hits.append(first)
            last_miss = max((i for i, p in enumerate(curve) if p["macro_f1"] < target), default=-1)
            if last_miss + 1 < len(curve):
                stable_hits.append(curve[last_miss + 1])
                stable_times[-1] = curve[last_miss + 1]["time_s"]
        thresholds[str(target)] = {
            "first": summarize_hits(first_hits),
            "sustained": summarize_hits(stable_hits),
            "sustained_times_s": stable_times,
            "drops_below": drops,
            "mean_seconds_at_or_above": statistics.mean(seconds_above[target]),
        }
    return {"runs": len(records), "held_time_mean_f1": statistics.mean(time_means), "thresholds": thresholds}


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
        if cutoff <= 0 or candidate["mechanism_trace"][-1]["time_s"] < cutoff:
            return stats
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
    pattern: str | list[str], baseline_method: str = "combined", *,
    seeds: list[int] | None = None, candidate: str | None = None, alpha: float | None = None,
) -> dict:
    patterns = [pattern] if isinstance(pattern, str) else pattern
    paths = {path for glob in patterns for path in Path("results").glob(glob)}
    records = [
        json.loads(line)
        for path in sorted(paths)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return compare_records(records, baseline_method, seeds=seeds, candidate=candidate, alpha=alpha)


def compare_records(
    records: list[dict], baseline_method: str, *,
    seeds: list[int] | None = None, candidate: str | None = None, alpha: float | None = None,
) -> dict:
    records = [
        r for r in records
        if (seeds is None or r["seed"] in seeds)
        and (alpha is None or r["alpha"] == alpha)
        and (candidate is None or r["method"] in (candidate, baseline_method))
    ]
    complete = [r for r in records if r["status"] == "complete"]
    if not complete:
        raise ValueError("No completed validation runs match this selection")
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
        if any(b.get("environment") != r.get("environment") for b, r in pairs):
            raise ValueError(f"Training environments differ for {method}")
        if not pairs:
            raise ValueError(f"No paired runs for {baseline_method} and {method} at alpha={alpha}")
        differences = [r["macro_f1"] - b["macro_f1"] for b, r in pairs]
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
            "group": "all_paired",
            "seeds": sorted(r["seed"] for _, r in pairs),
            "baseline_f1": statistics.mean(b["macro_f1"] for b, _ in pairs),
            "candidate_f1": statistics.mean(r["macro_f1"] for _, r in pairs),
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
            "baseline_worst20": statistics.mean(b["worst20_client_acc"] for b, _ in pairs),
            "candidate_worst20": statistics.mean(r["worst20_client_acc"] for _, r in pairs),
            "baseline_wan_mb": statistics.mean(b["wan_mb"] for b, _ in pairs),
            "candidate_wan_mb": statistics.mean(r["wan_mb"] for _, r in pairs),
            "baseline_local_steps": statistics.mean(b["total_local_steps"] for b, _ in pairs),
            "candidate_local_steps": statistics.mean(r["total_local_steps"] for _, r in pairs),
        }
        for key in ("total_mb", "cloud_syncs", "worst20_class_f1", "total_time_s"):
            result[f"baseline_{key}"] = statistics.mean(b[key] for b, _ in pairs)
            result[f"candidate_{key}"] = statistics.mean(r[key] for _, r in pairs)
        budget = pairs[0][0]["config"]["system"].get("report_budget")
        if budget is not None:
            result["report_budget"] = budget
            for pair in pairs:
                for row in pair:
                    if sum(len(t["responding_edges"]) for t in row["mechanism_trace"]) != budget:
                        raise ValueError("Incomplete report budget in paired run")
            totals = ("local_steps_so_far", "lan_bytes_so_far", "wan_bytes_so_far")
            result["same_steps_and_bytes"] = all(
                b["mechanism_trace"][-1][k] == r["mechanism_trace"][-1][k]
                for b, r in pairs for k in totals
            )
        if all(r.get("curve") and r["curve"][0]["time_s"] == 0 for pair in pairs for r in pair):
            baseline_curve = [time_mean_f1(b) for b, _ in pairs]
            candidate_curve = [time_mean_f1(r) for _, r in pairs]
            result["baseline_time_mean_f1"] = statistics.mean(baseline_curve)
            result["candidate_time_mean_f1"] = statistics.mean(candidate_curve)
            result["time_mean_f1_deltas"] = [c - b for b, c in zip(baseline_curve, candidate_curve)]
            if all(r["config"]["training"]["eval_interval_s"] == 0 for pair in pairs for r in pair):
                result["baseline_convergence"] = convergence([b for b, _ in pairs])
                result["candidate_convergence"] = convergence([r for _, r in pairs])
        if all(r["method_kwargs"].get("matrix_mode") and r["mechanism_trace"] for _, r in pairs):
            result["direction_diagnostics"] = direction_diagnostics(pairs)
        # Changing cloud arithmetic or only averaging the output cannot affect
        # the charged schedule. Infer this from options, including new variants.
        base_opts, variant_opts = (row["method_kwargs"] for row in pairs[0])
        changed = {
            key for key in base_opts.keys() | variant_opts.keys()
            if base_opts.get(key) != variant_opts.get(key)
        }
        output_only = bool(changed) and changed <= {"average_from_fraction", "smooth_output", "ema_updates"}
        same_schedule = bool(changed) and changed <= {
            "average_from_fraction", "smooth_output", "ema_updates", "matrix_mode", "server_momentum", "momentum_mode",
            "compensate_at_uplink", "nesterov_server", "weight_batch_deltas", "cloud_int4_target", "lan_int4_target",
            "defer_edge_update", "discount_stale", "cloud_gain", "correct_frequency",
            "prior_strength", "decay_prior", "lan_error_feedback", "error_feedback", "cache_strength",
        }
        same_slots = changed == {"client_sampling"} and {
            base_opts.get("client_sampling"), variant_opts.get("client_sampling")
        } == {"tier_aligned", "tier_flexible"}
        matched_schedule = same_slots or (
            same_schedule and all(a["mechanism_trace"] and b["mechanism_trace"] for a, b in pairs)
        )
        if matched_schedule:
            # A topology policy can choose different methods across seeds.
            matched_schedule = all(
                a["method_kwargs"] == base_opts and b["method_kwargs"] == variant_opts for a, b in pairs
            )
        if matched_schedule or (baseline_method, method) in {
            ("combined_short", "combined_short_decay"),
            ("combined_short_unnormalized", "combined_short_decay"),
            ("short_cycle", "short_deferred"),
            ("short_cycle", "short_rounded_cycle"),
        }:
            for base, candidate in pairs:
                if any(base[key] != candidate[key] for key in accounting_fields):
                    raise ValueError(f"Accounting mismatch for {method} seed {base['seed']}")
            result["accounting_matches"] = True
            if matched_schedule:
                for base, variant in pairs:
                    fields = ("cloud_sync", "time_s", "local_steps_so_far", "wan_bytes_so_far", "server_step_scale")
                    if "clients" in base["mechanism_trace"][0]:
                        fields += ("clients",)
                        if base_opts.get("pipeline"):
                            fields += ("version_lag",)
                    else:
                        fields += ("unique_clients", "lan_bytes_so_far")
                    if base_opts.get("cloud_buffer") is not None:
                        fields += ("responding_edges", "version_lags")
                    for a, b in zip(base["mechanism_trace"], variant["mechanism_trace"], strict=True):
                        if any(a[k] != b[k] for k in fields):
                            raise ValueError(f"Different schedule costs at sync {a['cloud_sync']}")
                result["per_sync_accounting_matches"] = True
        # Early completion leaves a held model, not more observations of training variation.
        if result.get("accounting_matches") and all(
            len(row["curve"]) >= 2 and row["curve"][-2]["time_s"] >= 0.75 * row["time_budget_s"]
            for pair in pairs for row in pair
        ):
            baseline_variation = []
            candidate_variation = []
            for base, candidate in pairs:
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
            ("deferred_delta4", "parallel_delta4"),
            ("short_rounded_cycle", "short_compact_cycle"),
        }:
            # Under the same anchor, check alignment before either run starts decay.
            same_fields = [
                "cloud_sync", "local_steps_so_far", "unique_clients", "delta_norm",
                "velocity_norm", "delta_velocity_cosine",
            ]
            if baseline_method in ("short_deferred", "deferred_delta4"):
                same_fields.extend(["lan_bytes_so_far", "wan_bytes_so_far"])
            prefix_lengths = []
            for base, candidate in pairs:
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
        if matched_schedule and output_only and "delta_norm" in pairs[0][0]["mechanism_trace"][0]:
            for base, candidate in pairs:
                for a, b in zip(base["mechanism_trace"], candidate["mechanism_trace"], strict=True):
                    if any(a[key] != b[key] for key in trace_fields):
                        raise ValueError(f"Averaged output affected training at sync {a['cloud_sync']}")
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
    parser.add_argument("--pattern", nargs="+", default=["team_val.jsonl"],
                        help="One or more input files or globs within results/")
    parser.add_argument("--baseline", default="combined")
    parser.add_argument("--candidate", help="Restrict to a single paired comparison")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--seeds", help="Comma-separated seed numbers for a fixed cohort")
    parser.add_argument("--output", default="results/team_pairs.json")
    args = parser.parse_args()
    result = summarize(
        args.pattern, args.baseline, candidate=args.candidate, alpha=args.alpha,
        seeds=[int(s) for s in args.seeds.split(",")] if args.seeds else None,
    )
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
