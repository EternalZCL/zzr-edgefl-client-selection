"""Replay short-step selection and billing from validation logs without training."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.model import build_model
from core.network import build_accountant, dense_bytes, sparse_bytes
from tracks.scheduling import client_batches


def replay(row: dict) -> dict:
    cfg, opts, seed = row["config"], row["method_kwargs"], row["seed"]
    if row["split"] != "val" or row["status"] != "complete":
        raise ValueError("Only completed validation runs can be replayed")
    if opts.get("local_step_policy") != "short":
        raise ValueError("Expected short-step training")
    ds = cfg["dataset"]
    count = ds["num_clients"] // ds["num_edges"]
    edges = {i: list(range(i * count, (i + 1) * count)) for i in range(ds["num_edges"])}
    meter = build_accountant(cfg, edges, seed)
    speeds = meter.client_multipliers
    # For the fixed three equally populated tiers the slowest client sets
    # the common short-step count. Each completed batch must pay for all clients.
    middle = sorted(speeds.values())[len(speeds) // 2]
    steps = int(opts.get("local_steps", 10) * middle / max(speeds.values()))
    steps = max(1, min(steps, meter.max_local_steps_per_sync))
    rounds = opts.get("edge_rounds_per_cloud", 3)
    schedule = client_batches(
        edges, speeds, seed=seed, sampling=opts.get("client_sampling", "uniform"),
        clients_per_edge=opts.get("clients_per_edge", 2), edge_rounds_per_cloud=rounds,
    )
    model = build_model(cfg["model"]["num_classes"]).state_dict()
    compact = opts.get("compact_dense_links") and not opts.get("rounding_only")
    dense = dense_bytes(model, 8 if compact else 32)
    params = sum(t.numel() for t in model.values())
    k = max(1, round(params * opts.get("topk_ratio", 0.15)))
    padded = opts.get("wan4_full_frame", False)
    down = dense_bytes(model, 4) if opts.get("downlink_delta4") and not padded else dense
    sparse = sparse_bytes(k, params, opts.get("value_bits", 16))
    up = {
        "topk": sparse,
        "dense_int8": dense_bytes(model, 8),
        "dense_int4": sparse if padded else dense_bytes(model, 4),
    }[opts.get("uplink_format", "topk")]

    slow_batches = 0
    groups = {eid: set() for eid in edges}
    synced_compute = 0.0
    active_batches = 0
    synced_batches = 0
    trace = row["mechanism_trace"]
    while True:
        seen = set()
        for _ in range(rounds):
            selected = next(schedule)
            clients = [cid for group in selected.values() for cid in group]
            if not meter.charge_edge_round(
                dict.fromkeys(clients, steps), dense, dict.fromkeys(clients, dense)
            ):
                break
            slow_batches += max(speeds[cid] for cid in clients) == max(speeds.values())
            active_batches += len(selected)
            if meter.cloud_syncs < 50:
                for eid, group in selected.items():
                    groups[eid].add(tuple(group))
            seen.update(clients)
        else:
            if not meter.charge_edge_to_cloud_sync(list(edges), down, dict.fromkeys(edges, up)):
                break
            point = trace[meter.cloud_syncs - 1]
            expected = {
                "cloud_sync": meter.cloud_syncs, "unique_clients": len(seen),
                "local_steps_so_far": meter.total_local_steps,
                "lan_bytes_so_far": meter.lan_bytes, "wan_bytes_so_far": meter.wan_bytes,
            }
            if any(point[key] != value for key, value in expected.items()) or abs(
                point["time_s"] - meter.total_time_s
            ) > 1e-8:
                raise ValueError(f"Trace mismatch at cloud sync {meter.cloud_syncs}, seed {seed}")
            synced_compute = meter.compute_time_s
            synced_batches = active_batches
            continue
        break
    if len(trace) != meter.cloud_syncs or any(row[k] != v for k, v in meter.summary().items()):
        raise ValueError(f"Final bill mismatch for {row['method']}, seed {seed}")
    return {
        "cloud_syncs": meter.cloud_syncs,
        "tail_batches": meter.edge_rounds - rounds * meter.cloud_syncs,
        "slow_batch_fraction": slow_batches / meter.edge_rounds,
        "compute_per_sync_s": synced_compute / meter.cloud_syncs,
        "updates_per_edge_per_sync": synced_batches / (len(edges) * meter.cloud_syncs),
        "clients_per_sync": mean(p["unique_clients"] for p in trace),
        "distinct_groups_per_edge_first50": mean(len(g) for g in groups.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="zzr_scope_*.jsonl", help="Glob under results/")
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted((ROOT / "results").glob(args.pattern)):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if args.methods is None or record["method"] in args.methods:
                groups[record["alpha"], record["method"]].append(replay(record))
    if not groups:
        parser.error("No matching records")
    for (alpha, method), rows in sorted(groups.items()):
        print(f"alpha={alpha:g} {method} n={len(rows)}",
              {k: round(mean(r[k] for r in rows), 6) for k in rows[0]})
