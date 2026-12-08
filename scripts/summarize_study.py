"""Summarize paired development results and audit matched computation and communication."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from scipy.stats import t


def summarize(pattern: str, baseline_method: str = "combined") -> dict:
    records = [
        json.loads(line)
        for path in sorted(Path("results").glob(pattern))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    complete = [r for r in records if r["status"] == "complete"]
    indexed = {(r["alpha"], r["method"], r["seed"]): r for r in complete}
    if len(indexed) != len(complete):
        raise ValueError("Duplicate method/alpha/seed runs: choose a single campaign before summarizing")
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
        new_seeds = [(b, r) for b, r in pairs if r["seed"] not in (1, 2)]
        for group, selected in [("all_paired", pairs), ("new_development_seeds", new_seeds)]:
            if not selected:
                continue
            differences = [r["macro_f1"] - b["macro_f1"] for b, r in selected]
            n = len(differences)
            mean = statistics.mean(differences)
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
                "positive_seeds": sum(d > 0 for d in differences),
                "paired_t_95_ci": [mean-radius, mean+radius] if radius is not None else None,
                "baseline_worst20": statistics.mean(b["worst20_client_acc"] for b, _ in selected),
                "candidate_worst20": statistics.mean(r["worst20_client_acc"] for _, r in selected),
                "baseline_wan_mb": statistics.mean(b["wan_mb"] for b, _ in selected),
                "candidate_wan_mb": statistics.mean(r["wan_mb"] for _, r in selected),
                "baseline_local_steps": statistics.mean(b["total_local_steps"] for b, _ in selected),
                "candidate_local_steps": statistics.mean(r["total_local_steps"] for _, r in selected),
            }
            if method == "combined_short_decay" and baseline_method in (
                "combined_short", "combined_short_unnormalized"
            ):
                for base, candidate in selected:
                    assert base["config"] == candidate["config"]
                    assert all(base[key] == candidate[key] for key in accounting_fields)
                result["accounting_matches"] = True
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
    parser.add_argument("--output", default="results/zzr_stability_summary.json")
    args = parser.parse_args()
    result = summarize(args.pattern, args.baseline)
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
