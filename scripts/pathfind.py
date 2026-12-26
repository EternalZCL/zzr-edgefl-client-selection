"""Paired team benchmark on the shared development split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.runner import load_config
from scripts.dev_study import run_study
from scripts.summarize_study import compare_records


METHODS = [
    "centralized", "local_only", "fedavg", "fedprox", "scaffold",
    "track_a_hierfl", "track_b_compression", "track_c_antidrift", "combined",
    # Hold the cloud downlink and output rule fixed, then change LAN and period in turn.
    "combined_fp16_tailavg", "combined_lan16_tailavg", "combined_lan16_tailavg_k2",
    "lan16_polar_tailavg", "lan16_polar_tailavg_k2",
    # Same INT8 schedule, with and without each cloud mechanism.
    "compact_aligned", "aligned_polar", "aligned_tailavg", "aligned_polar_tailavg",
]


def summarize_team(records: list[dict]) -> dict:
    cfg = records[0]["config"]
    seeds = sorted(cfg["seeds"]["dev"])
    expected = {(method, seed) for method in METHODS for seed in seeds}
    observed = {(row["method"], row["seed"]) for row in records}
    if observed != expected or len(records) != len(expected):
        raise ValueError(f"Expected one run per method and seed. Missing: {expected - observed}")
    for row in records:
        if row["status"] != "complete" or row["split"] != "val" or row["config"] != cfg:
            raise ValueError("Team results must share the same validation protocol")
        if row["total_time_s"] > cfg["system"]["time_budget_s"]:
            raise ValueError(f"Over budget: {row['method']}, seed {row['seed']}")

    summary_rows = []
    for name in METHODS:
        recs = sorted((r for r in records if r["method"] == name), key=lambda r: r["seed"])
        row = {
            "method": name,
            "f1_by_seed": {r["seed"]: r["macro_f1"] for r in recs},
            "f1_mean": float(np.mean([r["macro_f1"] for r in recs])),
            "f1_std": float(np.std([r["macro_f1"] for r in recs])),
            "acc_mean": float(np.mean([r["accuracy"] for r in recs])),
            "worst20_cli": float(np.mean([r["worst20_client_acc"] for r in recs])),
            "lan_mb": float(np.mean([r["lan_mb"] for r in recs])),
            "wan_mb": float(np.mean([r["wan_mb"] for r in recs])),
            "total_mb": float(np.mean([r["total_mb"] for r in recs])),
            "cloud_syncs": float(np.mean([r.get("cloud_syncs", 0) for r in recs])),
            "edge_rounds": float(np.mean([r.get("edge_rounds", 0) for r in recs])),
            "wall_s": float(np.mean([r["wall_seconds"] for r in recs])),
        }
        summary_rows.append(row)
        print(
            f"{name:20s} | F1={row['f1_mean']:.4f}±{row['f1_std']:.4f} | "
            f"Acc={row['acc_mean']:.4f} | W20Cli={row['worst20_cli']:.4f} | "
            f"WAN={row['wan_mb']:6.2f}MiB | Tot={row['total_mb']:6.2f}MiB | "
            f"Syncs={row['cloud_syncs']:4.1f}/{row['edge_rounds']:4.1f} | Wall={row['wall_s']:4.1f}s"
        )

    comparisons = {}
    for name, base, candidate in [
        ("polar", "compact_aligned", "aligned_polar"),
        ("average", "compact_aligned", "aligned_tailavg"),
        ("polar_after_average", "aligned_tailavg", "aligned_polar_tailavg"),
        ("average_after_polar", "aligned_polar", "aligned_polar_tailavg"),
        ("lan16", "combined_fp16_tailavg", "combined_lan16_tailavg"),
        ("period", "combined_lan16_tailavg", "combined_lan16_tailavg_k2"),
        ("polar_on_lan16_k3", "combined_lan16_tailavg", "lan16_polar_tailavg"),
        ("polar_on_lan16_k2", "combined_lan16_tailavg_k2", "lan16_polar_tailavg_k2"),
        ("period_after_polar", "lan16_polar_tailavg", "lan16_polar_tailavg_k2"),
    ]:
        comparison = compare_records(
            records, base, candidate=candidate, seeds=seeds, alpha=cfg["dataset"]["dirichlet_alpha"],
        )
        [pair] = comparison["comparisons"]
        comparisons[name] = pair
        print(f"{name}: {100 * pair['paired_delta']:+.3f} pp, {pair['positive_seeds']}/{len(seeds)} wins")

    # Difference in differences, evaluated within each seed before averaging.
    interaction = [
        joint - alone for joint, alone in zip(
            comparisons["average_after_polar"]["paired_deltas"],
            comparisons["average"]["paired_deltas"], strict=True,
        )
    ]
    return {
        "config": cfg, "seeds": seeds, "methods": summary_rows, "comparisons": comparisons,
        "interaction_by_seed": dict(zip(seeds, interaction)),
        "mean_interaction": float(np.mean(interaction)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/team_val.jsonl"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch operations")
    parser.add_argument("--summarize", nargs="+", type=Path, metavar="LOG", help="Read existing logs without training.")
    args = parser.parse_args()
    if args.summarize:
        records = [
            json.loads(line) for path in args.summarize
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
    else:
        cfg = load_config()
        if args.deterministic:
            cfg["deterministic"] = True
        if args.device:
            cfg["device"] = args.device
        records = run_study(cfg, METHODS, cfg["seeds"]["dev"], "team_val", args.output, args.jobs)

    summary = args.output.with_name(args.output.stem + "_summary.json")
    summary.write_text(json.dumps(summarize_team(records), indent=2), encoding="utf-8")
