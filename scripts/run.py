"""Run one registered method on a development or final evaluation split."""

from __future__ import annotations

import argparse
from functools import partial
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import BASELINES, run_local_only_reference
from core.runner import load_config, run_experiment
from tracks import COMBINED_METHODS, DIRECT_METHODS, TRACKS
from tracks.topology import ROUTES

STUDY_METHODS = {**COMBINED_METHODS, **DIRECT_METHODS}

ALL_METHODS = {**BASELINES, **TRACKS}
METHOD_NAMES = sorted([*ALL_METHODS, "local_only"])


def add_wan_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--wan-mbps", type=float, nargs=2, metavar=("UP", "DOWN"),
                        help="Shared WAN uplink and downlink rates in Mbps")
    parser.add_argument("--wan-mib", type=float, help="Limit total WAN uploads plus downloads in MiB")
    parser.add_argument("--total-mib", type=float, help="Limit combined LAN and WAN traffic in MiB")


def configure_wan(cfg: dict, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    for link, amount in (("wan", args.wan_mib), ("total", args.total_mib)):
        if amount is None:
            continue
        if not np.isfinite(amount) or amount * 2**20 < 1:
            parser.error(f"--{link}-mib must provide at least one byte")
        if "report_budget" in cfg["system"]:
            parser.error("Choose either traffic caps or a fixed report count")
        cfg["system"][f"{link}_budget_bytes"] = int(amount * 2**20)
    if args.wan_mbps is not None:
        up, down = args.wan_mbps
        if min(up, down) <= 0:
            parser.error("WAN rates must be positive")
        cfg["system"].update(wan_uplink_mbps=up, wan_downlink_mbps=down)


def add_training_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", type=lambda text: [int(seed) for seed in text.split(",")],
                        help="Comma-separated seeds, defaults to config for the split")
    parser.add_argument("--alpha", type=float, help="Override Dirichlet alpha")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch operations")
    add_wan_options(parser)


def configure_training(cfg: dict, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    configure_wan(cfg, args, parser)
    if args.deterministic:
        cfg["deterministic"] = True
    if args.device:
        cfg["device"] = args.device
    if args.alpha is not None:
        cfg["dataset"]["dirichlet_alpha"] = args.alpha


def check_seeds(cfg: dict, seeds: list[int], split: str) -> None:
    held_out = set(cfg["seeds"]["test"])
    if split == "test" and not set(seeds) <= held_out:
        raise ValueError("Use the registered test seeds for final evaluation")
    if split == "val" and set(seeds) & held_out.union(cfg["seeds"]["previous_test"]):
        raise ValueError("Test seeds cannot be used for development")


def run_method(method: str, cfg: dict, seed: int, split: str, *, diagnostics: bool = False) -> dict:
    limited = "wan_budget_bytes" in cfg["system"] or "total_budget_bytes" in cfg["system"]
    if limited and method not in ROUTES and method not in DIRECT_METHODS:
        if not COMBINED_METHODS.get(method, {}).get("cloud_buffer"):
            raise ValueError("Traffic caps require direct, buffered gateway or adaptive training")
    trace = []
    decision = {}
    if method == "local_only":
        record = run_local_only_reference(cfg, seed, split=split)
        record["config"] = cfg
    else:
        fn = ALL_METHODS[method]
        if method in ROUTES:
            fn = partial(fn, decision=decision, diagnostics=trace if diagnostics else None)
        elif diagnostics and method in STUDY_METHODS:
            fn = partial(fn, diagnostics=trace)
        record = run_experiment(method, fn, cfg, seed, split=split, log_path=None)
    if decision:
        record["topology"] = decision
    record["method_kwargs"] = STUDY_METHODS.get(decision.get("chosen", method), {})
    if diagnostics:
        record["mechanism_trace"] = trace
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cloud-Edge-End FL benchmark method.")
    parser.add_argument("--method", required=True, choices=METHOD_NAMES)
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--budget", type=float, default=None, help="Override time_budget_s.")
    parser.add_argument("--no-log", action="store_true", help="Do not append to results/experiments.jsonl.")
    add_training_options(parser)
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_training(cfg, args, parser)
    if args.budget is not None:
        cfg["system"]["time_budget_s"] = args.budget
    seeds = args.seeds or cfg["seeds"]["dev" if args.split == "val" else "test"]
    check_seeds(cfg, seeds, args.split)

    records = []
    for seed in seeds:
        rec = run_method(args.method, cfg, seed, args.split)
        if not args.no_log:
            output = Path("results/experiments.jsonl")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        records.append(rec)
        if "topology" in rec:
            plan = rec["topology"]
            counts = {name: bill["cloud_syncs"] for name, bill in plan["forecasts"].items()}
            print(f"Topology={plan['chosen']} | projected cloud updates={counts}")
        print(
            f"[{rec['method']} | split={rec['split']} | seed={seed} | alpha={rec['alpha']}] "
            f"Macro-F1={rec['macro_f1']:.4f} | Acc={rec['accuracy']:.4f} | "
            f"Worst20Cli={rec['worst20_client_acc']:.4f} | "
            f"WAN={rec['wan_mb']:.2f}MiB | Total={rec['total_mb']:.2f}MiB | "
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
            f"WAN={np.mean(wans):.2f}MiB | Total={np.mean(tots):.2f}MiB | "
            f"AvgWall={np.mean(walls):.1f}s"
        )


if __name__ == "__main__":
    main()
