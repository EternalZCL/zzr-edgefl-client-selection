"""Evaluate a pre-training routing rule against both fixed deployments on paired logs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import log1p
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.model import build_model
from core.network import build_accountant
from scripts.check_schedule import replay
from scripts.summarize_study import convergence
from tracks.topology import ROUTES, plan_topology


def add_gateway_reference(rows: list[dict], reference: list[dict], policy: str = "adaptive") -> list[dict]:
    """Reuse an uncapped gateway only if the entire trajectory survives the new limit."""
    cfg = rows[0]["config"]
    cap = cfg["system"]["wan_budget_bytes"]
    seeds = {r["seed"] for r in rows}
    result = list(rows)
    for row in reference:
        if row["method"] != ROUTES[policy][1] or row["seed"] not in seeds:
            continue
        original = row["config"]
        if "wan_budget_bytes" in original["system"]:
            raise ValueError("Expected an uncapped gateway reference")
        capped = {**original, "system": {**original["system"], "wan_budget_bytes": cap}}
        if capped != cfg or row["environment"] != rows[0]["environment"]:
            raise ValueError("Gateway reference must match the training configuration and environment")
        candidate = {**row, "config": capped}
        replay(candidate)
        result.append(candidate)
    return result


def log_update_score(row: dict) -> float:
    """Offline sensitivity check, integrating log(1 + completed updates) over time."""
    horizon = row["time_budget_s"]
    # At update i, the log score grows by log(i + 1) - log(i) for the remaining time.
    return sum(
        log1p(1 / i) * (horizon - point["time_s"])
        for i, point in enumerate(row["mechanism_trace"], start=1)
    ) / horizon


def assess(rows: list[dict], policy: str = "adaptive") -> dict:
    direct, gateway = ROUTES[policy]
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
        if row["config"] != cfg or row["environment"] != rows[0]["environment"]:
            raise ValueError("Use paired trajectories from a single configuration and environment")
        if row["split"] != "val" or row["status"] != "complete":
            raise ValueError("Use complete validation pairs")
        if method in paired[seed]:
            raise ValueError(f"Duplicate {method} for seed {seed}")
        paired[seed][method] = row

    runs = defaultdict(list)
    decisions = []
    for seed, pair in sorted(paired.items()):
        plan = plan_topology(
            build_accountant(cfg, edges, seed), edges, seed, template,
            cfg["system"].get("wan_budget_bytes"), cfg["system"].get("total_budget_bytes"), policy=policy,
        )
        chosen = plan["chosen"]
        for method, bill in plan["forecasts"].items():
            if any(pair[method][k] != v for k, v in bill.items()):
                raise ValueError(f"Incorrect forecast for {method} seed {seed}")
            runs[method].append(pair[method])
        # A repeat through the adaptive entry point checks implementation parity.
        # It is not another observation for the same seed.
        selected = pair[chosen]
        if policy in pair:
            actual = pair[policy]
            if actual["topology"] != plan or actual["curve"] != selected["curve"]:
                raise ValueError(f"Adaptive trajectory mismatch for seed {seed}")
        runs[policy].append(selected)
        best = max(pair[direct]["macro_f1"], pair[gateway]["macro_f1"])
        held = {name: convergence([pair[name]], targets=())["held_time_mean_f1"] for name in (direct, gateway)}
        log_choice = max((direct, gateway), key=lambda name: log_update_score(pair[name]))
        decisions.append({
            "seed": seed, "chosen": chosen,
            "log_choice": log_choice, "log_gap_to_best_held": max(held.values()) - held[log_choice],
            "direct_updates": pair[direct]["cloud_syncs"], "gateway_updates": pair[gateway]["cloud_syncs"],
            "direct_f1": pair[direct]["macro_f1"], "gateway_f1": pair[gateway]["macro_f1"],
            "gap_to_best": best - selected["macro_f1"],
            "gap_to_best_held": max(held.values()) - held[chosen],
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
    # Hindsight upper bound for picking one fixed path per seed without a probe.
    gain_over_fixed = {}
    for metric, gap in (("final_f1", "gap_to_best"), ("held_f1", "gap_to_best_held")):
        oracle = metrics[policy][metric] + mean(d[gap] for d in decisions)
        gain_over_fixed[metric] = oracle - max(metrics[direct][metric], metrics[gateway][metric])
    return {
        "oracle_gain_over_fixed": gain_over_fixed,
        "decisions": decisions, "counts": dict(Counter(d["chosen"] for d in decisions)),
        "best_count": sum(d["gap_to_best"] == 0 for d in decisions),
        "mean_gap_to_best": mean(d["gap_to_best"] for d in decisions),
        "best_held_count": sum(d["gap_to_best_held"] == 0 for d in decisions),
        "mean_gap_to_best_held": mean(d["gap_to_best_held"] for d in decisions),
        "log_best_held_count": sum(d["log_gap_to_best_held"] == 0 for d in decisions),
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Paired validation logs grouped by WAN setting")
    parser.add_argument("--gateway-reference", type=Path, action="append",
                        help="Replay uncapped gateway logs under the requested cap. Repeat for multiple files.")
    parser.add_argument("--policy", choices=ROUTES, default="adaptive")
    parser.add_argument("--combine", action="store_true", help="Pair trajectories from multiple files for one setting")
    args = parser.parse_args()
    methods = (*ROUTES[args.policy], args.policy)
    groups = defaultdict(list)
    for path in args.files:
        with path.open(encoding="utf-8") as stream:
            rows = [r for r in map(json.loads, stream) if r["method"] in methods]
        if not rows:
            parser.error(f"No topology pair in {path}")
        key = "combined" if args.combine else path.stem
        if args.gateway_reference:
            cap = rows[0]["config"]["system"]["wan_budget_bytes"]
            key = f"{cap / 2**20:g} MiB"
        groups[key].extend(rows)
    reference = []
    for path in args.gateway_reference or []:
        with path.open(encoding="utf-8") as stream:
            reference.extend(map(json.loads, stream))
    results = {}
    for key, rows in groups.items():
        if args.gateway_reference:
            rows = add_gateway_reference(rows, reference, args.policy)
        results[key] = assess(rows, args.policy)
        if args.gateway_reference:
            results[key]["gateway_reference"] = [str(path) for path in args.gateway_reference]
    print(json.dumps(results, indent=2))
