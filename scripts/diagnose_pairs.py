"""Offline attribution of pair weights in the previous validation runs."""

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
    edges = {i: list(range(6*i, 6*i+6)) for i in range(4)}
    draws = client_batches(
        edges, speeds, seed=seed, sampling=record["method_kwargs"]["client_sampling"],
        clients_per_edge=2, edge_rounds_per_cloud=3,
    )
    # First-order coefficient of each client's update before Top-K, momentum
    # and time decay. Local updates in different batches have different anchors.
    weights = np.zeros_like(target)
    for _ in range(record["cloud_syncs"]):
        for _ in range(3):
            for eid, pair in next(draws).items():
                weights[pair] += target[edges[eid]].sum() / 3 * n[pair] / n[pair].sum()
    weights /= record["cloud_syncs"]
    if not np.isclose(weights.sum(), 1):
        raise ValueError("The client coefficients must add to one")
    class_gap = (weights - target) @ (counts / n[:, None])
    tail = [p["macro_f1"] for p in record["curve"] if p["time_s"] >= .75*record["time_budget_s"]]
    return {
        "seed": seed, "method": record["method"], "macro_f1": record["macro_f1"],
        "client_tv": float(np.abs(weights - target).sum() / 2),
        "class_tv": float(np.abs(class_gap).sum() / 2),
        "tail_std": float(np.std(tail)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_scope_*.jsonl")
    parser.add_argument("--output", type=Path, default=Path("results/zzr_speed_diagnosis.json"))
    args = parser.parse_args()
    methods = ("short_compact_cycle", "compact_aligned")
    rows = [
        diagnose(r) for path in sorted((ROOT / "results").glob(args.pattern))
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        if r["method"] in methods and r["alpha"] == .1 and 35 <= r["seed"] <= 46
    ]
    index = {(r["method"], r["seed"]): r for r in rows}
    if len(rows) != 24 or len(index) != 24:
        raise ValueError("Expected one observation per method on seeds 35 through 46")
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for method in methods:
        print(method, {k: round(float(np.mean([r[k] for r in rows if r["method"] == method])), 6)
                       for k in ("client_tv", "class_tv", "tail_std", "macro_f1")})
    print("seed, aligned minus cycle: F1, client TV, class TV, tail std (percentage points)")
    for seed in range(35, 47):
        a, b = (index[method, seed] for method in methods)
        print(seed, *(round(100*(b[k]-a[k]), 4) for k in ("macro_f1", "client_tv", "class_tv", "tail_std")))
