"""Pathfinding benchmark: verify headroom, SNR, CPU speed, and starter tracks on Dev Val."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import BASELINES, run_local_only_reference
from core.runner import load_config, run_experiment
from tracks import TRACKS


def main() -> None:
    cfg = load_config("configs/default.yaml")
    seeds = cfg["seeds"]["dev"]
    alpha = float(cfg["dataset"]["dirichlet_alpha"])
    budget = float(cfg["system"]["time_budget_s"])

    out_jsonl = Path("results/pathfind.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_jsonl.exists():
        out_jsonl.unlink()

    print(f"=== Pathfinding on Dev Val (Fashion-MNIST, alpha={alpha}, B={budget}s, seeds={seeds}) ===")

    ordered = [
        ("centralized", BASELINES["centralized"]),
        ("local_only", None),
        ("fedavg", BASELINES["fedavg"]),
        ("fedprox", BASELINES["fedprox"]),
        ("scaffold", BASELINES["scaffold"]),
        ("track_a_hierfl", TRACKS["track_a_hierfl"]),
        ("track_b_compression", TRACKS["track_b_compression"]),
        ("track_c_antidrift", TRACKS["track_c_antidrift"]),
        ("combined", TRACKS["combined"]),
    ]

    summary_rows = []
    for name, fn in ordered:
        recs = []
        for seed in seeds:
            if fn is None:
                rec = run_local_only_reference(cfg, seed=seed, split="val", alpha_override=alpha)
                with open(out_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                rec = run_experiment(
                    method_name=name,
                    method_fn=fn,
                    cfg=cfg,
                    seed=seed,
                    split="val",
                    alpha_override=alpha,
                    log_path=out_jsonl,
                )
            recs.append(rec)

        row = {
            "method": name,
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
            f"WAN={row['wan_mb']:6.2f}MB | Tot={row['total_mb']:6.2f}MB | "
            f"Syncs={row['cloud_syncs']:4.1f}/{row['edge_rounds']:4.1f} | Wall={row['wall_s']:4.1f}s"
        )

    by_name = {r["method"]: r for r in summary_rows}
    headroom = by_name["centralized"]["f1_mean"] - by_name["fedavg"]["f1_mean"]
    gain_combined = by_name["combined"]["f1_mean"] - by_name["fedavg"]["f1_mean"]
    wan_reduction = (1.0 - by_name["combined"]["wan_mb"] / max(1e-6, by_name["fedavg"]["wan_mb"])) * 100.0
    print("=" * 96)
    print(f"Headroom (Centralized - FedAvg):  {headroom:+.4f} Macro-F1")
    print(f"Combined vs FedAvg gain:          {gain_combined:+.4f} Macro-F1 | WAN change: {-wan_reduction:+.1f}%")

    Path("results/pathfind_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
