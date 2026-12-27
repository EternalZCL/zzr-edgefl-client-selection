"""Replay edge selection and billing from validation logs without training."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.model import build_model
from core.network import SAMPLE_COUNT_BYTES, build_accountant, dense_bytes, sparse_bytes
from tracks import COMBINED_METHODS, DIRECT_METHODS
from tracks.direct import direct_rounds
from tracks.edge_events import training_events
from tracks.scheduling import client_batches
from tracks.topology import ROUTES, plan_topology


def bitmap_size(params: int, k: int, bits: int) -> int:
    # Calculate directly from the wire layout, independently of the encoder.
    scales = (k + 63) // 64 if bits == 8 else 0
    return 16 + (params + 7) // 8 + k * (bits // 8) + 4 * scales


def packed_size(length: int, bits: int, pack_trits: bool = False) -> int:
    scales = 4 * ((length + 63) // 64)
    if bits == 8:
        return scales + length
    if bits == 2 and pack_trits:
        return scales + (length + 4) // 5
    values = (length + 1) // 2 if bits == 4 else bits * ((length + 7) // 8)
    return scales + values


def ranked_size(model, rank: int, factor_bits: int) -> int:
    matrix = max(model.values(), key=lambda value: value.numel())
    remaining = sum(v.numel() for v in model.values()) - matrix.numel()
    factors = rank * sum(matrix.shape)
    return packed_size(remaining, 4) + packed_size(factors, factor_bits)


def replay(row: dict) -> dict:
    cfg, opts, seed = row["config"], row["method_kwargs"], row["seed"]
    if row["split"] != "val" or row["status"] != "complete":
        raise ValueError("Only completed validation runs can be replayed")
    if not row["mechanism_trace"]:
        raise ValueError("Expected a fusion run with completed cloud syncs")
    ds = cfg["dataset"]
    count = ds["num_clients"] // ds["num_edges"]
    edges = {i: list(range(i * count, (i + 1) * count)) for i in range(ds["num_edges"])}
    meter = build_accountant(cfg, edges, seed)
    speeds = meter.client_multipliers
    model = build_model(cfg["model"]["num_classes"]).state_dict()
    rank = opts.get("client_rank")
    factor_bits = opts.get("factor_bits", 8)
    pack_trits = opts.get("pack_trits", False)
    method = row["method"]
    visit_budget = cfg["system"].get("visit_budget")
    wan_budget = cfg["system"].get("wan_budget_bytes")
    total_budget = cfg["system"].get("total_budget_bytes")

    def check_limits():
        if visit_budget is not None and sum(meter.client_participations.values()) != visit_budget:
            raise ValueError(f"Visit budget mismatch for {method}, seed {seed}")
        if wan_budget is not None and meter.wan_bytes > wan_budget:
            raise ValueError(f"WAN cap exceeded for {method}, seed {seed}")
        if total_budget is not None and meter.total_bytes > total_budget:
            raise ValueError(f"Total traffic cap exceeded for {method}, seed {seed}")

    if method in ROUTES:
        plan = plan_topology(meter, edges, seed, model, wan_budget, total_budget, policy=method)
        method = plan["chosen"]
        if plan != row["topology"] or opts != (DIRECT_METHODS | COMBINED_METHODS)[method]:
            raise ValueError(f"Topology decision mismatch for seed {seed}")
        if any(row[k] != v for k, v in plan["forecasts"][method].items()):
            raise ValueError(f"Forecast disagrees with the realized bill for seed {seed}")
    if method in DIRECT_METHODS:
        width = opts["clients_per_edge"]
        schedule = client_batches(
            edges, speeds, seed=seed, sampling=opts.get("client_sampling", "tier_aligned"),
            clients_per_edge=width, edge_rounds_per_cloud=count // width,
        )
        down_size = packed_size(row["num_params"], opts.get("downlink_bits", 4), pack_trits)
        up_size = ranked_size(model, rank, factor_bits) if rank else packed_size(row["num_params"], 4)
        trace = row["mechanism_trace"]
        pipeline = opts.get("pipeline", False)
        rounds = direct_rounds(
            meter, schedule, down_size, up_size + SAMPLE_COUNT_BYTES, pipeline=pipeline,
            wan_budget_bytes=wan_budget, total_budget_bytes=total_budget, local_steps=opts.get("local_steps", 4),
            visit_budget=visit_budget,
        )
        for selected, lag in rounds:
            point = trace[meter.cloud_syncs - 1]
            remaining = meter.remaining_time_s / meter.time_budget_s
            if wan_budget:
                remaining = min(remaining, 1 - meter.wan_bytes / wan_budget)
            if total_budget:
                remaining = min(remaining, 1 - meter.total_bytes / total_budget)
            if visit_budget is not None:
                updates = visit_budget // (width * len(edges))
                remaining = (updates - meter.cloud_syncs + 0.5) / updates
            expected = {
                "clients": selected, "cloud_sync": meter.cloud_syncs, "time_s": meter.total_time_s,
                "local_steps_so_far": meter.total_local_steps, "wan_bytes_so_far": meter.wan_bytes,
            }
            if pipeline:
                expected["version_lag"] = lag
            step_scale = min(1.0, 2.0 * remaining)
            if any(point[k] != v for k, v in expected.items()) or abs(point["server_step_scale"] - step_scale) > 1e-8:
                raise ValueError(f"Direct round mismatch at {meter.cloud_syncs}, seed {seed}")
        if len(trace) != meter.cloud_syncs or any(row[k] != v for k, v in meter.summary().items()):
            raise ValueError(f"Direct bill mismatch for {row['method']}, seed {seed}")
        check_limits()
        return {"cloud_syncs": meter.cloud_syncs, "visits": sum(meter.client_participations.values())}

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
    params = sum(t.numel() for t in model.values())
    blocks = {bits: packed_size(params, bits) for bits in (2, 3, 4)}
    lan_bits = 32 if opts.get("rounding_only") else opts.get("lan_bits", 32)
    lan = packed_size(params, lan_bits, pack_trits) if lan_bits in blocks else dense_bytes(model, lan_bits)
    down_bits = 32 if opts.get("rounding_only") else opts.get("cloud_downlink_bits", 32)
    down = packed_size(params, down_bits, pack_trits) if down_bits in blocks else dense_bytes(model, down_bits)
    lan_upload = blocks[lan_bits] if lan_bits in blocks else lan
    if rank:
        lan_upload = ranked_size(model, rank, factor_bits)
    elif opts.get("lan_topk_ratio") is not None:
        lan_upload = bitmap_size(params, max(1, round(params * opts["lan_topk_ratio"])), 8)
    elif isinstance(opts.get("lan_uplink_bits"), (list, tuple)):
        large, small = opts["lan_uplink_bits"]
        lengths = [v.numel() for v in model.values()]
        index = lengths.index(max(lengths))
        lan_upload = (packed_size(sum(lengths[:index]), small) + packed_size(lengths[index], large)
                      + packed_size(sum(lengths[index + 1:]), small))
    elif "lan_uplink_bits" in opts:
        lan_upload = blocks[opts["lan_uplink_bits"]]
    elif opts.get("lan_int4_uplink"):
        lan_upload = blocks[4]
    k = max(1, round(params * opts.get("topk_ratio", 0.15)))
    if opts.get("uplink_format") == "client":
        upload = lan_upload
    elif opts.get("uplink_format") == "dense_int8":
        upload = dense_bytes(model, 8)
    elif opts.get("uplink_format") == "bitmap":
        upload = bitmap_size(params, k, opts.get("value_bits", 16))
    else:
        upload = sparse_bytes(k, params, opts.get("value_bits", 16))
    edge_uploads = dict.fromkeys(edges, upload + SAMPLE_COUNT_BYTES)

    if opts.get("cloud_buffer") is not None:
        versions = dict.fromkeys(edges, 0)
        visits = dict.fromkeys(edges, 0)
        participating = {eid: set() for eid in edges}
        lags = []
        trace = row["mechanism_trace"]
        report_budget = cfg["system"].get("report_budget")
        if visit_budget is not None:
            report_budget = visit_budget // (rounds * opts.get("clients_per_edge", 2))
        eager = opts.get("eager_upload", False)
        arrivals = 0
        events = training_events(
            meter, schedule, list(edges), steps, rounds, lan, lan_upload + SAMPLE_COUNT_BYTES,
            down, upload + SAMPLE_COUNT_BYTES, opts["cloud_buffer"], opts.get("sync_first_half", False),
            report_budget=report_budget, balance_sites=opts.get("balance_sites", False), eager_upload=eager,
            wan_budget_bytes=wan_budget, total_budget_bytes=total_budget,
            clients_per_edge=opts.get("clients_per_edge", 2), fill_idle=opts.get("fill_idle", False),
        )
        for batch, selected, responding in events:
            if batch is None and selected:
                arrivals += 1
            for eid, clients in selected.items():
                participating[eid].update(clients)
            if not responding:
                continue
            index = meter.cloud_syncs - 1
            point = trace[index]
            ages = [index - versions[e] for e in responding]
            expected = {
                "cloud_sync": index + 1, "responding_edges": responding, "version_lags": ages,
                "unique_clients": sum(len(participating[e]) for e in responding),
                "lan_bytes_so_far": meter.lan_bytes, "wan_bytes_so_far": meter.wan_bytes,
                "local_steps_so_far": meter.total_local_steps,
            }
            if opts.get("smooth_output") or opts.get("ema_updates"):
                expected["output_average_count"] = index + 1
            if any(point[k] != v for k, v in expected.items()) or abs(point["time_s"] - meter.total_time_s) > 1e-8:
                raise ValueError(f"Event mismatch at update {index + 1} for {row['method']}, seed {seed}")
            lags.extend(ages)
            if opts.get("decay_server_step"):
                if report_budget and not cfg["training"].get("keep_clock_decay"):
                    progress = (len(lags) - len(ages) / 2) / report_budget
                else:
                    progress = meter.total_time_s / meter.time_budget_s
                    if wan_budget:
                        progress = max(progress, meter.wan_bytes / wan_budget)
                    if total_budget:
                        progress = max(progress, meter.total_bytes / total_budget)
                if abs(point["server_step_scale"] - min(1, 2 * (1 - progress))) > 1e-8:
                    raise ValueError(f"Step scale mismatch at update {index + 1}")
            for eid in responding:
                versions[eid] = index + 1
                visits[eid] += 1
                participating[eid].clear()
            if opts.get("balance_sites") and max(visits.values()) - min(visits.values()) > 1:
                raise ValueError("A site submitted twice in one balanced sweep")
        check_limits()
        if eager:
            charged_up = arrivals * (upload + SAMPLE_COUNT_BYTES)
            if arrivals < len(lags) or charged_up + len(lags) * down != meter.wan_bytes:
                raise ValueError("Early uploads do not reconcile with replies")
        if report_budget and (len(lags) != report_budget or meter.edge_rounds != rounds * report_budget):
            raise ValueError("Fixed report run has unfinished work")
        if len(trace) != meter.cloud_syncs or any(row[k] != v for k, v in meter.summary().items()):
            raise ValueError(f"Final event bill mismatch for {row['method']}, seed {seed}")
        return {
            "cloud_updates": meter.cloud_syncs, "edge_reports": len(lags),
            "tail_site_batches": meter.edge_rounds - rounds * len(lags),
            "tail_uploads": arrivals - len(lags) if eager else 0,
            "mean_lag": mean(lags), "max_lag": max(lags),
            "min_reports": min(visits.values()), "max_reports": max(visits.values()),
        }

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
                {cid: steps[cid] for cid in clients}, lan, dict.fromkeys(clients, lan_upload + SAMPLE_COUNT_BYTES)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="team_val.jsonl", help="Glob under results/")
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted((ROOT / "results").glob(args.pattern)):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("mechanism_trace") and (args.methods is None or record["method"] in args.methods):
                stats = replay(record)
                method = record["method"]
                if method in ROUTES:
                    method = f"{method}/{record['topology']['chosen']}"
                groups[record["alpha"], method].append(stats)
    if not groups:
        parser.error("No matching records")
    for (alpha, method), rows in sorted(groups.items()):
        print(f"alpha={alpha:g} {method} n={len(rows)}",
              {k: round(mean(r[k] for r in rows), 6) for k in rows[0]})
