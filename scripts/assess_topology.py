"""Evaluate a pre-training routing rule against both fixed deployments on paired logs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.model import build_model
from core.network import build_accountant
from scripts.summarize_study import convergence
from tracks.topology import DIRECT, GATEWAY, plan_topology


def assess(rows: list[dict]) -> dict:
    cfg = rows[0]["config"]
    if cfg["training"]["eval_interval_s"] != 0:
        raise ValueError("Held-model scores require per-update validation")
    ds = cfg["dataset"]
    width = ds["num_clients"] // ds["num_edges"]
    edges = {e: list(range(e * width, (e + 1) * width)) for e in range(ds["num_edges"])}
    template = build_model(cfg["model"]["num_classes"]).state_dict()
    paired = defaultdict(dict)
    for row in rows:
        seed, method = row["seed"], row["method"]
        if row["config"] != cfg or row["split"] != "val" or row["status"] != "complete":
            raise ValueError("Use complete validation pairs from a single configuration")
        if method in paired[seed]:
            raise ValueError(f"Duplicate {method} for seed {seed}")
        paired[seed][method] = row

    runs = defaultdict(list)
    decisions = []
    for seed, pair in sorted(paired.items()):
        plan = plan_topology(
            build_accountant(cfg, edges, seed), edges, seed, template, cfg["system"].get("wan_budget_bytes"),
        )
        chosen = plan["chosen"]
        for method, bill in plan["forecasts"].items():
            if any(pair[method][k] != v for k, v in bill.items()):
                raise ValueError(f"Incorrect forecast for {method} seed {seed}")
            runs[method].append(pair[method])
        # A repeat through the adaptive entry point checks implementation parity.
        # It is not another observation for the same seed.
        selected = pair[chosen]
        if "adaptive" in pair:
            actual = pair["adaptive"]
            if actual["topology"] != plan or actual["curve"] != selected["curve"]:
                raise ValueError(f"Adaptive trajectory mismatch for seed {seed}")
        runs["adaptive"].append(selected)
        best = max(pair[DIRECT]["macro_f1"], pair[GATEWAY]["macro_f1"])
        decisions.append({
            "seed": seed, "chosen": chosen,
            "direct_updates": pair[DIRECT]["cloud_syncs"], "gateway_updates": pair[GATEWAY]["cloud_syncs"],
            "direct_f1": pair[DIRECT]["macro_f1"], "gateway_f1": pair[GATEWAY]["macro_f1"],
            "gap_to_best": best - selected["macro_f1"],
        })

    metrics = {}
    for name, group in runs.items():
        cv = convergence(group, targets=(0.88,))
        metrics[name] = {
            "final_f1": mean(row["macro_f1"] for row in group),
            "held_f1": cv["held_time_mean_f1"], "stable_88": cv["thresholds"]["0.88"]["sustained"],
            "wan_mib": mean(row["wan_mb"] for row in group),
            "total_mib": mean(row["total_mb"] for row in group),
            "seconds_at_88": cv["thresholds"]["0.88"]["mean_seconds_at_or_above"],
        }
    return {
        "decisions": decisions, "counts": dict(Counter(d["chosen"] for d in decisions)),
        "best_count": sum(d["gap_to_best"] == 0 for d in decisions),
        "mean_gap_to_best": mean(d["gap_to_best"] for d in decisions), "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="One paired validation file per WAN setting")
    args = parser.parse_args()
    results = {}
    for path in args.files:
        with path.open(encoding="utf-8") as stream:
            results[path.stem] = assess([json.loads(line) for line in stream])
    print(json.dumps(results, indent=2))
