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

from scripts.dev_study import load_config, run_study


METHODS = [
    "centralized", "local_only", "fedavg", "fedprox", "scaffold",
    "track_a_hierfl", "track_b_compression", "track_c_antidrift", "combined",
    # Hold the cloud downlink and output rule fixed, then change LAN and period in turn.
    "combined_fp16_tailavg", "combined_lan16_tailavg", "combined_lan16_tailavg_k2",
    "lan16_polar_tailavg_k2",
    # Same INT8 schedule, with and without each cloud mechanism.
    "compact_aligned", "aligned_polar", "aligned_tailavg", "aligned_polar_tailavg",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/team_val.jsonl"))
    args = parser.parse_args()
    cfg = load_config()
    records = run_study(cfg, METHODS, cfg["seeds"]["dev"], "team_val", args.output, args.jobs)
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

    summary = args.output.with_name(args.output.stem + "_summary.json")
    summary.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
