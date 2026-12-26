"""Paired validation studies with committed code, configuration and mechanism traces."""

from __future__ import annotations

import argparse
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from baselines import BASELINES
from core.runner import load_config, run_experiment
from tracks import TRACKS
from tracks.combined import (
    ALIGNED_OPTIONS, ALIGNED_POLAR_OPTIONS, COMPACT_CYCLE_OPTIONS, COMPACT_OPTIONS,
    FLEXIBLE_OPTIONS, FULL_SYNC_OPTIONS, SHORT_SYNC_OPTIONS, run_combined,
)

VARIANTS = {
    "combined": {},
    "combined_no_momentum": {"server_momentum": 0.0},
    "combined_cycle": {"client_sampling": "cycle"},
    "combined_dense8": {"uplink_format": "dense_int8"},
    "combined_dense8_no_momentum": {"uplink_format": "dense_int8", "server_momentum": 0.0},
    "combined_tail_average": {"average_from_fraction": 0.75},
    "combined_step_decay": {"decay_server_step": True},
    "combined_matched_time": {"local_step_policy": "matched_time"},
    "combined_matched_decay": {"local_step_policy": "matched_time", "decay_server_step": True},
    "combined_short_decay": SHORT_SYNC_OPTIONS,
    "short_cycle": {**SHORT_SYNC_OPTIONS, "client_sampling": "cycle"},
    "short_deferred": {
        **SHORT_SYNC_OPTIONS, "client_sampling": "cycle", "defer_edge_update": True,
    },
    "short_parallel": FULL_SYNC_OPTIONS,
    "short_compact": COMPACT_OPTIONS,
    "short_compact_cycle": COMPACT_CYCLE_OPTIONS,
    "compact_local_pairs": {**COMPACT_OPTIONS, "client_sampling": "tier_local"},
    "compact_aligned": ALIGNED_OPTIONS,
    "aligned_raw_anchor": {**ALIGNED_OPTIONS, "compensate_at_uplink": True},
    "aligned_nesterov": {**ALIGNED_OPTIONS, "nesterov_server": True},
    "aligned_polar": ALIGNED_POLAR_OPTIONS,
    "aligned_root": {**ALIGNED_OPTIONS, "matrix_mode": "root"},
    "cycle_polar": {**COMPACT_CYCLE_OPTIONS, "matrix_mode": "polar"},
    "polar_up4": {**ALIGNED_POLAR_OPTIONS, "uplink_format": "dense_int4"},
    "polar_down4": {**ALIGNED_POLAR_OPTIONS, "downlink_delta4": True},
    "polar_wan4": {**ALIGNED_POLAR_OPTIONS, "uplink_format": "dense_int4", "downlink_delta4": True},
    "polar_up4_frame": {**ALIGNED_POLAR_OPTIONS, "uplink_format": "dense_int4", "wan4_full_frame": True},
    "polar_wan4_frame": {
        **ALIGNED_POLAR_OPTIONS, "uplink_format": "dense_int4",
        "downlink_delta4": True, "wan4_full_frame": True,
    },
    "compact_flexible": FLEXIBLE_OPTIONS,
    "aligned_mass": {**ALIGNED_OPTIONS, "weight_batch_deltas": True},
    "cycle_mass": {**COMPACT_CYCLE_OPTIONS, "weight_batch_deltas": True},
    "speed_batches": {**COMPACT_OPTIONS, "client_sampling": "speed_batches"},
    "shuffled_slots": {**COMPACT_OPTIONS, "client_sampling": "shuffled_slots"},
    "short_rounded_cycle": {**COMPACT_CYCLE_OPTIONS, "rounding_only": True},
    "combined_short": {"local_step_policy": "short"},
    "combined_short_unnormalized": {"local_steps": 4, "decay_server_step": True},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", required=True,
        choices=sorted(set(BASELINES) | set(TRACKS) | set(VARIANTS)),
    )
    parser.add_argument("--seeds", default="1,2")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--output", default="results/zzr_stability.jsonl")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    cfg = load_config(ROOT / "configs/default.yaml")
    cfg["dataset"]["dirichlet_alpha"] = args.alpha
    # The other research branch also used 201–205 for official test evaluation.
    if set(seeds) & (set(cfg["seeds"]["test"]) | set(range(201, 206))):
        raise ValueError("Reserved final-test seeds cannot be used for development")
    relevant_paths = [
        "core", "baselines", "tracks", "scripts", "configs", "tests", "pyproject.toml", "uv.lock",
    ]
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *relevant_paths],
        cwd=ROOT, text=True,
    )
    if dirty.strip():
        raise RuntimeError(
            "Commit experiment code and configuration before recording runs:\n" + dirty
        )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    command = subprocess.list2cmdline([
        "uv", "run", "--locked", "--default-index", "https://mirrors.aliyun.com/pypi/simple/",
        "python", "scripts/dev_study.py", *sys.argv[1:],
    ])
    environment = {
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "platform": platform.platform(), "threads": 4,
    }
    for seed in seeds:
        for method in args.methods:
            trace: list[dict] = []
            kwargs = VARIANTS.get(method, {})
            fn = (
                partial(run_combined, **kwargs, diagnostics=trace)
                if method in VARIANTS else {**BASELINES, **TRACKS}[method]
            )
            metadata = {
                "phase": args.phase, "source_commit": revision, "config": cfg,
                "method_kwargs": kwargs, "command": command, "environment": environment,
                "started_at": datetime.now().astimezone().isoformat(),
            }
            print(f"START {args.phase} {method} seed={seed} alpha={args.alpha}", flush=True)
            try:
                record = run_experiment(
                    method, fn, cfg, seed, split="val", alpha_override=args.alpha, log_path=None
                )
            except Exception as exc:
                failure = {
                    **metadata, "status": "failed", "method": method, "seed": seed,
                    "alpha": args.alpha, "split": "val", "error": repr(exc),
                }
                with output.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(failure, ensure_ascii=False) + "\n")
                raise
            record.update(metadata)
            record.update(status="complete", mechanism_trace=trace)
            with output.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"DONE {method} seed={seed} F1={record['macro_f1']:.6f} "
                f"WAN={record['wan_mb']:.4f} steps={record['total_local_steps']} "
                f"syncs={record['cloud_syncs']} wall={record['wall_seconds']:.2f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
