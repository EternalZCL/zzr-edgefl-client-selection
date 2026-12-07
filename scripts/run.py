"""Unified CLI entry point for running any baseline or AI-Loop track."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import BASELINES, run_local_only_reference
from core.runner import load_config, run_experiment
from tracks import TRACKS

ALL_METHODS = {**BASELINES, **TRACKS}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cloud-Edge-End FL benchmark method.")
    parser.add_argument(
        "--method",
        required=True,
        choices=sorted(list(ALL_METHODS.keys()) + ["local_only"]),
        help="Method name to execute.",
    )
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    parser.add_argument("--seeds", default="1,2", help="Comma-separated seeds (dev: 1,2; test: 101,102,103).")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="Evaluation split.")
    parser.add_argument("--alpha", type=float, default=None, help="Override Dirichlet alpha.")
    parser.add_argument("--budget", type=float, default=None, help="Override time_budget_s.")
    parser.add_argument("--no-log", action="store_true", help="Do not append to results/experiments.jsonl.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    log_path = None if args.no_log else "results/experiments.jsonl"

    records = []
    for seed in seeds:
        if args.method == "local_only":
            rec = run_local_only_reference(cfg, seed=seed, split=args.split, alpha_override=args.alpha)
        else:
            rec = run_experiment(
                method_name=args.method,
                method_fn=ALL_METHODS[args.method],
                cfg=cfg,
                seed=seed,
                split=args.split,
                alpha_override=args.alpha,
                budget_override=args.budget,
                log_path=log_path,
            )
        records.append(rec)
        print(
            f"[{rec['method']} | split={rec['split']} | seed={seed} | alpha={rec['alpha']}] "
            f"Macro-F1={rec['macro_f1']:.4f} | Acc={rec['accuracy']:.4f} | "
            f"Worst20Cli={rec['worst20_client_acc']:.4f} | "
            f"WAN={rec['wan_mb']:.2f}MB | Total={rec['total_mb']:.2f}MB | "
            f"Wall={rec['wall_seconds']:.1f}s"
        )

    if len(records) > 1:
        f1s = [r["macro_f1"] for r in records]
        accs = [r["accuracy"] for r in records]
        wans = [r["wan_mb"] for r in records]
        tots = [r["total_mb"] for r in records]
        w20s = [r["worst20_client_acc"] for r in records]
        walls = [r["wall_seconds"] for r in records]
        print("-" * 92)
        print(
            f"SUMMARY ({args.method}, n={len(records)}): "
            f"Macro-F1={np.mean(f1s):.4f}±{np.std(f1s):.4f} | "
            f"Acc={np.mean(accs):.4f}±{np.std(accs):.4f} | "
            f"Worst20Cli={np.mean(w20s):.4f} | "
            f"WAN={np.mean(wans):.2f}MB | Total={np.mean(tots):.2f}MB | "
            f"AvgWall={np.mean(walls):.1f}s"
        )


if __name__ == "__main__":
    main()
