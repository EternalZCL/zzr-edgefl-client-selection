"""Paired validation studies with source state, configuration and mechanism traces."""

from __future__ import annotations

import argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from core.dataset import PARTITIONS, prepare_data
from core.runner import configure_cpu, load_config
from scripts.run import ALL_METHODS, add_wan_options, check_seeds, configure_wan, run_method
from tracks import COMBINED_METHODS, DIRECT_METHODS


def run_trial(cfg: dict, method: str, seed: int) -> dict:
    started_at = datetime.now().astimezone().isoformat()
    record = run_method(method, cfg, seed, "val", diagnostics=True)
    budget = cfg["system"].get("report_budget")
    if budget is not None:
        count = sum(len(t["responding_edges"]) for t in record["mechanism_trace"])
        if count != budget:
            raise ValueError(f"Only {count}/{budget} reports completed before the deadline")
    visits = cfg["system"].get("visit_budget")
    if visits is not None:
        trace = record["mechanism_trace"]
        if method in DIRECT_METHODS:
            completed = sum(len(t["clients"]) for t in trace)
        else:
            opts = record["method_kwargs"]
            per_report = opts.get("clients_per_edge", 2) * opts.get("edge_rounds_per_cloud", 3)
            completed = per_report * sum(len(t["responding_edges"]) for t in trace)
        if completed != visits:
            raise ValueError(f"{method} aggregated only {completed}/{visits} visits before the deadline")
    record.update(status="complete", started_at=started_at)
    return record


def run_study(cfg: dict, methods: list[str], seeds: list[int], phase: str,
              output: Path, jobs: int) -> list[dict]:
    check_seeds(cfg, seeds, "val")
    configure_cpu()
    relevant_paths = [
        "core", "baselines", "tracks", "scripts", "configs", "tests", "pyproject.toml", "uv.lock",
    ]
    dirty = ""
    revision = None
    if (ROOT / ".git").exists() and shutil.which("git"):
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", *relevant_paths],
            cwd=ROOT, text=True,
        )
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    prepare_data(Path(cfg["dataset"]["data_dir"]), "val")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "phase": phase, "source_commit": revision if not dirty.strip() else None,
        "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform(), "threads": torch.get_num_threads(),
        },
    }
    if dirty.strip():
        metadata.update(base_commit=revision, working_tree_changes=dirty.splitlines())
        print("Using local experiment changes. The base commit alone cannot reproduce this run.")
    if cfg.get("device") == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requires a GPU-enabled PyTorch environment")
        metadata["environment"]["gpu"] = torch.cuda.get_device_name()
    records = []
    # Serial GPU runs can reuse the interpreter and avoid loading PyTorch twice.
    executor = ThreadPoolExecutor if jobs == 1 else ProcessPoolExecutor
    with output.open("x", encoding="utf-8") as log, executor(max_workers=jobs) as pool:
        trials = {
            pool.submit(run_trial, cfg, method, seed): (method, seed)
            for method in methods for seed in seeds
        }
        for future in as_completed(trials):
            method, seed = trials[future]
            try:
                record = future.result()
            except Exception as exc:
                failure = {
                    **metadata, "status": "failed", "method": method, "seed": seed,
                    "alpha": cfg["dataset"]["dirichlet_alpha"], "config": cfg,
                    "split": "val", "error": repr(exc),
                }
                print(json.dumps(failure), file=log, flush=True)
                if isinstance(exc, FloatingPointError):
                    print(f"{method} seed={seed} diverged: {exc}", flush=True)
                    continue
                for pending in trials:
                    pending.cancel()
                raise
            record.update(metadata)
            print(json.dumps(record), file=log, flush=True)
            records.append(record)
            print(
                f"{len(records)}/{len(trials)} {method} seed={seed} F1={record['macro_f1']:.6f} "
                f"WAN={record['wan_mb']:.4f} MiB steps={record['total_local_steps']} "
                f"syncs={record['cloud_syncs']} wall={record['wall_seconds']:.2f}s",
                flush=True,
            )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", required=True, choices=sorted([*ALL_METHODS, "local_only"]))
    parser.add_argument("--seeds")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--partition", choices=PARTITIONS,
                        help="Keep Dirichlet sizes with shuffled examples (quantity) or split evenly (iid)")
    work = parser.add_mutually_exclusive_group()
    work.add_argument("--reports", type=int, help="Fix total site reports and anneal by report progress")
    work.add_argument("--visits", type=int, help="Match client visits across direct and buffered deployments")
    parser.add_argument("--keep-clock-decay", action="store_true",
                        help="Retain the original time-based decay when capping site reports")
    add_wan_options(parser)
    parser.add_argument("--delay-ms", nargs=2, type=float, metavar=("LAN", "WAN"),
                        help="Fixed latency per transfer direction in milliseconds")
    parser.add_argument("--every-update", action="store_true", help="Evaluate at every model update")
    parser.add_argument("--cuda-curve", action="store_true", help="Evaluate intermediate checkpoints on CUDA")
    parser.add_argument("--phase", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch operations")
    args = parser.parse_args()
    cfg = load_config()
    if args.every_update:
        cfg["training"]["eval_interval_s"] = 0.0
    if args.cuda_curve:
        if args.device != "cuda":
            parser.error("--cuda-curve requires --device cuda")
        cfg["training"]["cuda_curve"] = True
    if args.visits is not None:
        if args.visits <= 0 or args.keep_clock_decay or args.wan_mib or args.total_mib:
            parser.error("--visits requires a positive count, visit-based decay and no traffic caps")
        for method in args.methods:
            if method in DIRECT_METHODS:
                group = DIRECT_METHODS[method]["clients_per_edge"] * cfg["dataset"]["num_edges"]
            else:
                opts = COMBINED_METHODS.get(method, {})
                if not opts.get("cloud_buffer") or opts.get("sync_first_half"):
                    parser.error(f"--visits requires a fixed buffer or direct rounds ({method})")
                sites = cfg["dataset"]["num_edges"] if opts.get("balance_sites") else opts["cloud_buffer"]
                group = sites * opts.get("clients_per_edge", 2) * opts.get("edge_rounds_per_cloud", 3)
            if args.visits % group:
                parser.error(f"--visits must be a multiple of {group} for {method}")
        cfg["system"]["visit_budget"] = args.visits
    if args.reports is not None:
        for method in args.methods:
            size = COMBINED_METHODS.get(method, {}).get("cloud_buffer")
            if not size or args.reports <= 0 or args.reports % size:
                parser.error(f"--reports requires complete groups for each buffered method ({method})")
        cfg["system"]["report_budget"] = args.reports
        if args.keep_clock_decay:
            cfg["training"]["keep_clock_decay"] = True
    if args.deterministic:
        cfg["deterministic"] = True
    if args.device:
        cfg["device"] = args.device
    if args.partition is not None:
        cfg["dataset"]["partition"] = args.partition
    if args.alpha is not None:
        cfg["dataset"]["dirichlet_alpha"] = args.alpha
    configure_wan(cfg, args, parser)
    if args.delay_ms is not None:
        if min(args.delay_ms) < 0:
            parser.error("Link latency must be nonnegative")
        lan, wan = args.delay_ms
        cfg["system"].update(lan_rtt_s=lan / 1000, wan_rtt_s=wan / 1000)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["seeds"]["dev"]
    output = args.output or Path("results") / f"{args.phase}.jsonl"
    run_study(cfg, args.methods, seeds, args.phase, output, args.jobs)
