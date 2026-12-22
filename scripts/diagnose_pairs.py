"""Estimate effective weights from complete validation sweeps, without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.dataset import _dirichlet_partition
from core.network import build_client_multipliers
from tracks.scheduling import client_batches


def training_counts(cfg: dict, seed: int) -> np.ndarray:
    ds = cfg["dataset"]
    classes = cfg["model"]["num_classes"]
    # The shared loader concatenates equal-sized class blocks before splitting.
    # Reproduce only those training labels. No images or holdouts are needed.
    labels = np.repeat(np.arange(classes), ds["train_samples"] // classes)
    indices = _dirichlet_partition(
        labels, ds["num_clients"], ds["dirichlet_alpha"], ds["min_samples_per_client"],
        np.random.default_rng(seed * 1009 + 17), classes,
    )
    return np.stack([np.bincount(labels[ix], minlength=classes) for ix in indices])


def diagnose(record: dict) -> dict:
    if record["status"] != "complete" or record["split"] != "val":
        raise ValueError("Expected a completed validation trajectory")
    cfg, seed = record["config"], record["seed"]
    counts = training_counts(cfg, seed)
    n = counts.sum(axis=1)
    target = n / n.sum()
    speeds = build_client_multipliers(len(n), cfg["system"]["compute_multipliers"], seed)
    num_edges = cfg["dataset"]["num_edges"]
    size = len(n) // num_edges
    edges = {e: list(range(e * size, (e + 1) * size)) for e in range(num_edges)}
    draws = client_batches(
        edges, speeds, seed=seed, sampling=record["method_kwargs"]["client_sampling"],
        clients_per_edge=2, edge_rounds_per_cloud=3,
    )
    # First-order coefficient of each client's update before Top-K, momentum
    # and time decay. Local updates in different batches have different anchors.
    weights = np.zeros_like(target)
    visits = np.zeros_like(n)
    for _ in range(record["cloud_syncs"]):
        for _ in range(3):
            for eid, group in next(draws).items():
                visits[group] += 1
                weights[group] += target[edges[eid]].sum() / 3 * n[group] / n[group].sum()
    if not np.all(visits == record["cloud_syncs"]):
        raise ValueError("Only schedules that cover every client once per cycle are supported")
    weights /= record["cloud_syncs"]
    # An idle edge contributes no local change in that batch. Preserve its
    # effect on the total coefficient separately from the normalized shares.
    scale = float(weights.sum())
    weights /= scale
    class_gap = (weights - target) @ (counts / n[:, None])
    tail = [p["macro_f1"] for p in record["curve"] if p["time_s"] >= .75*record["time_budget_s"]]
    return {
        "seed": seed, "method": record["method"], "macro_f1": record["macro_f1"],
        "coefficient_sum": scale,
        "client_tv": float(np.abs(weights - target).sum() / 2),
        "class_tv": float(np.abs(class_gap).sum() / 2),
        "tail_std": float(np.std(tail)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_scope_*.jsonl")
    parser.add_argument("--output", type=Path, default=Path("results/zzr_speed_diagnosis.json"))
    parser.add_argument("--methods", nargs=2, default=("short_compact_cycle", "compact_aligned"),
                        choices=("short_compact_cycle", "compact_aligned", "speed_batches", "shuffled_slots"))
    parser.add_argument("--seeds", type=int, nargs=2, default=(35, 46), metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    methods = args.methods
    seeds = range(args.seeds[0], args.seeds[1] + 1)
    rows = [
        diagnose(r) for path in sorted((ROOT / "results").glob(args.pattern))
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        if r["method"] in methods and r["alpha"] == .1 and r["seed"] in seeds
    ]
    index = {(r["method"], r["seed"]): r for r in rows}
    if not seeds or len(rows) != 2 * len(seeds) or len(index) != len(rows):
        raise ValueError("Expected one complete observation for each method and seed")
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for method in methods:
        print(method, {k: round(float(np.mean([r[k] for r in rows if r["method"] == method])), 6)
                       for k in ("coefficient_sum", "client_tv", "class_tv", "tail_std", "macro_f1")})
    print(f"seed, {methods[1]} minus {methods[0]}: F1, client TV, class TV, tail std (percentage points)")
    for seed in seeds:
        a, b = (index[method, seed] for method in methods)
        print(seed, *(round(100*(b[k]-a[k]), 4) for k in ("macro_f1", "client_tv", "class_tv", "tail_std")))
