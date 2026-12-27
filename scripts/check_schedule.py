"""Replay selection and billing, and compare validation reruns without training."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.model import build_model
from core.network import SAMPLE_COUNT_BYTES, build_accountant, dense_bytes, sparse_bytes
from tracks.scheduling import client_batches


DIRECT_METHODS = {"fedavg", "fedprox", "scaffold"}


def replay_direct(row: dict, meter) -> dict:
    """FedAvg/FedProx send a sample count. SCAFFOLD sends a second dense vector instead."""
    cfg = row["config"]
    settings = cfg["training"]
    clients = list(range(cfg["dataset"]["num_clients"]))
    rng = np.random.default_rng(row["seed"] * 31 + 7)
    model = build_model(cfg["model"]["num_classes"])
    size = dense_bytes(model.state_dict(), 32)
    down, up = (size, size + SAMPLE_COUNT_BYTES) if row["method"] != "scaffold" else (2 * size, 2 * size)
    while True:
        selected = sorted(rng.choice(clients, size=settings["clients_per_round"], replace=False).tolist())
        if not meter.charge_direct_cloud_round(
            dict.fromkeys(selected, settings["local_steps"]), down, dict.fromkeys(selected, up)
        ):
            break
    if any(row[k] != v for k, v in meter.summary().items()):
        raise ValueError(f"Final bill mismatch for {row['method']}, seed {row['seed']}")
    return {"cloud_syncs": meter.cloud_syncs, "total_local_steps": meter.total_local_steps}


def replay(row: dict) -> dict:
    cfg, opts, seed = row["config"], row["method_kwargs"], row["seed"]
    if row["split"] != "val" or row["status"] != "complete":
        raise ValueError("Only completed validation runs can be replayed")
    ds = cfg["dataset"]
    count = ds["num_clients"] // ds["num_edges"]
    edges = {i: list(range(i * count, (i + 1) * count)) for i in range(ds["num_edges"])}
    meter = build_accountant(cfg, edges, seed)
    if row["method"] in DIRECT_METHODS:
        return replay_direct(row, meter)
    if not row["mechanism_trace"]:
        raise ValueError("Expected a fusion run with completed cloud syncs")
    speeds = meter.client_multipliers
    policy = opts.get("local_step_policy", "fixed")
    steps = dict.fromkeys(speeds, opts.get("local_steps", 10))
    if policy != "fixed":
        middle = median(speeds.values())
        for cid, speed in speeds.items():
            count = int(steps[cid] * middle / speed)
            steps[cid] = max(1, min(count, meter.max_local_steps_per_sync))
        if policy == "short":
            steps = dict.fromkeys(speeds, min(steps.values()))
    rounds = opts.get("edge_rounds_per_cloud", 3)
    schedule = client_batches(
        edges, speeds, seed=seed, sampling=opts.get("client_sampling", "uniform"),
        clients_per_edge=opts.get("clients_per_edge", 2), edge_rounds_per_cloud=rounds,
    )
    model = build_model(cfg["model"]["num_classes"]).state_dict()
    lan = dense_bytes(model, 32 if opts.get("rounding_only") else opts.get("lan_bits", 32))
    lan_down = lan_up = lan
    if not opts.get("lan4_full_frame"):
        if opts.get("lan4") in ("relay", "both"):
            lan_down = dense_bytes(model, 4)
        if opts.get("lan4") in ("upload", "both"):
            lan_up = dense_bytes(model, 4)
    down = dense_bytes(model, 32 if opts.get("rounding_only") else opts.get("cloud_downlink_bits", 32))
    padded = opts.get("wan4_full_frame", False)
    if padded and opts.get("cloud_downlink_bits") == 4:
        down = dense_bytes(model, 8)
    params = sum(t.numel() for t in model.values())
    k = max(1, round(params * opts.get("topk_ratio", 0.15)))
    if opts.get("uplink_format") == "dense_int8":
        upload = dense_bytes(model, 8)
    elif opts.get("uplink_format") == "dense_int4" and not padded:
        upload = dense_bytes(model, 4)
    else:
        upload = sparse_bytes(k, params, opts.get("value_bits", 16))
    edge_uploads = dict.fromkeys(edges, upload + SAMPLE_COUNT_BYTES)

    slow_batches = 0
    groups = {eid: set() for eid in edges}
    synced_compute = 0.0
    active_batches = 0
    synced_batches = 0
    trace = row["mechanism_trace"]
    average_start = opts.get("average_from_fraction")
    average_count = 0
    while True:
        seen = set()
        for _ in range(rounds):
            selected = next(schedule)
            clients = [cid for group in selected.values() for cid in group]
            if not meter.charge_edge_round(
                {cid: steps[cid] for cid in clients}, lan if meter.cloud_syncs == 0 else lan_down,
                dict.fromkeys(clients, lan_up + SAMPLE_COUNT_BYTES),
            ):
                break
            slow_batches += max(speeds[cid] for cid in clients) == max(speeds.values())
            active_batches += len(selected)
            if meter.cloud_syncs < 50:
                for eid, group in selected.items():
                    groups[eid].add(tuple(group))
            seen.update(clients)
        else:
            if not meter.charge_edge_to_cloud_sync(list(edges), down, edge_uploads):
                break
            point = trace[meter.cloud_syncs - 1]
            if average_start is not None and meter.total_time_s >= average_start * meter.time_budget_s:
                average_count += 1
            expected = {
                "output_average_count": average_count,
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


def validation_rows(pattern: str, methods: list[str] | None):
    for path in sorted((ROOT / "results").glob(pattern)):
        with path.open(encoding="utf-8") as log:
            for line in log:
                record = json.loads(line)
                if methods is not None and record["method"] not in methods:
                    continue
                if record.get("mechanism_trace") or record["method"] in DIRECT_METHODS:
                    yield record


def stable_fields(record: dict) -> dict:
    """Keep evaluation, settings, diagnostics and the entire simulated bill."""
    drop = {"timestamp", "started_at", "command", "phase", "source_commit", "wall_seconds"}
    result = {k: v for k, v in record.items() if k not in drop}
    timers = {"matrix_wall_s", "int4_wall_s", "lan4_wall_s", "tail_lan4_wall_s"}
    result["mechanism_trace"] = [
        {k: v for k, v in p.items() if k not in timers} for p in record["mechanism_trace"]
    ]
    return result


def check_repeats(originals: list[dict], repeats: list[dict]) -> None:
    def key(row):
        return row["alpha"], row["method"], row["seed"]

    if not repeats:
        raise ValueError("No validation repeats matched")
    indexed = {key(r): r for r in originals}
    if len(indexed) != len(originals):
        raise ValueError("Select a single original campaign without duplicate runs")
    for repeat in repeats:
        replay(repeat)
        original = indexed[key(repeat)]
        if stable_fields(original) != stable_fields(repeat):
            raise ValueError(f"Different training output for {key(repeat)}")
    print(f"Verified {len(repeats)} matching reruns, excluded from the original sample counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="team_val.jsonl", help="Glob under results/")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--repeat-pattern", help="Separate glob for deterministic reruns under results/")
    args = parser.parse_args()
    groups = defaultdict(list)
    originals = []
    for record in validation_rows(args.pattern, args.methods):
        groups[record["alpha"], record["method"]].append(replay(record))
        if args.repeat_pattern:
            originals.append(record)
    if not groups:
        parser.error("No matching records")
    if args.repeat_pattern:
        check_repeats(originals, list(validation_rows(args.repeat_pattern, args.methods)))
    for (alpha, method), rows in sorted(groups.items()):
        print(f"alpha={alpha:g} {method} n={len(rows)}",
              {k: round(mean(r[k] for r in rows), 6) for k in rows[0]})
