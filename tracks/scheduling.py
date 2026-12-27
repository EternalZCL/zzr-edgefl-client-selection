"""Client batches for hierarchical training, using only topology and system speeds."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count, cycle, islice

import numpy as np


def remaining_fraction(meter, wan_budget_bytes: int | None, total_budget_bytes: int | None = None) -> float:
    remaining = meter.remaining_time_s / meter.time_budget_s
    if wan_budget_bytes is not None:
        remaining = min(remaining, 1 - meter.wan_bytes / wan_budget_bytes)
    if total_budget_bytes is not None:
        remaining = min(remaining, 1 - meter.total_bytes / total_budget_bytes)
    return remaining


def local_step_counts(meter, steps, policy):
    """Allocate fixed, speed-adjusted or common short visits."""
    speeds = meter.client_multipliers
    if policy == "fixed":
        return dict.fromkeys(speeds, steps)
    limit = meter.max_local_steps_per_sync
    reference = float(np.median(list(speeds.values())))
    counts = {
        cid: max(1, min(limit, int(steps * reference / speed)))
        for cid, speed in speeds.items()
    }
    if policy == "short":
        return dict.fromkeys(speeds, min(counts.values()))
    return counts


def _draw_within_limits(pool, speeds, limits, k, rng):
    """Draw each group uniformly from the remaining clients that fit its slot."""
    pending = list(pool)
    groups = []
    for limit in limits:
        eligible = [cid for cid in pending if speeds[cid] <= limit]
        group = rng.choice(eligible, size=k, replace=False).tolist()
        groups.append(group)
        pending = [cid for cid in pending if cid not in group]
    return groups


def _speed_batches(edge_clients, multipliers, seed, k, rounds, *, shuffle_members):
    """Keep the global batch size fixed, letting each edge fill its own slots."""
    width = len(edge_clients) * k
    owner = {cid: eid for eid, clients in edge_clients.items() for cid in clients}
    if len(owner) != width * rounds:
        raise ValueError("Speed batches require exactly one visit per device per cycle")
    ranked = sorted(owner, key=multipliers.__getitem__)
    slots = []
    for start in range(0, len(ranked), width):
        groups = {}
        for cid in ranked[start:start + width]:
            groups.setdefault(owner[cid], []).append(cid)
        slots.append(groups)
    order_rng = np.random.default_rng([seed, 0, 31])
    member_rng = np.random.default_rng(seed * 31 + 7)
    while True:
        # The ablation preserves the number of connections on each edge in
        # every batch. Only the identities filling its slots are randomized.
        if shuffle_members:
            queues = {e: iter(member_rng.permutation(pool).tolist())
                      for e, pool in sorted(edge_clients.items())}
        for t in order_rng.permutation(rounds):
            batch = {}
            for eid, members in sorted(slots[t].items()):
                batch[eid] = (sorted(next(queues[eid]) for _ in members)
                              if shuffle_members else sorted(members))
            yield batch


def client_batches(
    edge_clients: dict[int, list[int]],
    multipliers: dict[int, float],
    *,
    seed: int,
    sampling: str,
    clients_per_edge: int,
    edge_rounds_per_cloud: int,
) -> Iterator[dict[int, list[int]]]:
    """Yield one simultaneous batch per edge, with deterministic client order."""
    if sampling == "tier_static":
        first_sweep = client_batches(
            edge_clients, multipliers, seed=seed, sampling="tier_aligned",
            clients_per_edge=clients_per_edge, edge_rounds_per_cloud=edge_rounds_per_cloud,
        )
        yield from cycle(islice(first_sweep, edge_rounds_per_cloud))
        return
    if sampling in ("speed_batches", "shuffled_slots"):
        yield from _speed_batches(
            edge_clients, multipliers, seed, clients_per_edge, edge_rounds_per_cloud,
            shuffle_members=sampling == "shuffled_slots",
        )
        return
    ranked = sampling in ("tier_local", "tier_aligned", "tier_flexible", "tier_distinct")
    if sampling == "tier_distinct" and (clients_per_edge != 2 or edge_rounds_per_cloud != 2):
        raise ValueError("Distinct pairs require two batches of two clients per report")
    if not ranked and sampling not in ("uniform", "cycle"):
        raise ValueError(f"Unknown client sampling method: {sampling}")
    edges = sorted(edge_clients)
    rng = np.random.default_rng(seed * 31 + 7)
    queues = {eid: [] for eid in edges}
    batch_rngs = {}
    for eid in edges:
        size = len(edge_clients[eid])
        if sampling == "cycle" and size % min(clients_per_edge, size):
            raise ValueError("Cycle sampling requires equal-sized batches per edge")
        if ranked:
            if sampling == "tier_distinct" and size < 6:
                raise ValueError("At least three pairs are needed to avoid overlap across sweeps")
            if size % clients_per_edge:
                raise ValueError("Tier scheduling requires equal-sized batches within a site sweep")
            # Reproduce the same batch order locally without sending tier data.
            stream = eid if sampling == "tier_local" else 0
            batch_rngs[eid] = np.random.default_rng([seed, stream, 31])

    if sampling == "tier_flexible":
        # The j-th fastest simultaneous batch has to accommodate the j*k-th
        # fastest device at every edge. These limits depend only on the system.
        ordered = [sorted(multipliers[c] for c in edge_clients[eid]) for eid in edges]
        limits = [max(row[j - 1] for row in ordered)
                  for j in range(clients_per_edge, len(ordered[0]) + 1, clients_per_edge)]

    previous = {}
    for batch_index in count():
        selected = {}
        for eid in edges:
            pool = edge_clients[eid]
            k = min(clients_per_edge, len(pool))
            if sampling == "uniform":
                chosen = rng.choice(pool, size=k, replace=False).tolist()
            else:
                if not queues[eid]:
                    if sampling == "tier_flexible":
                        groups = _draw_within_limits(pool, multipliers, limits, k, rng)
                    else:
                        queue = rng.permutation(pool).tolist()
                        if ranked:
                            # Break speed ties randomly without changing the
                            # pairs between the local and aligned order arms.
                            queue.sort(key=multipliers.__getitem__)
                        groups = np.asarray(queue).reshape(-1, k)
                    if ranked:
                        groups = batch_rngs[eid].permutation(groups)
                    if sampling == "tier_distinct" and batch_index % 2:
                        # A split report straddles sweeps. At most two fresh pairs overlap its first pair.
                        used = previous[eid]
                        slot = next(i for i, pair in enumerate(groups) if used.isdisjoint(pair))
                        groups[[0, slot]] = groups[[slot, 0]]
                    queues[eid] = groups.ravel().tolist()
                chosen = queues[eid][:k]
                del queues[eid][:k]
            selected[eid] = sorted(chosen)
            if sampling == "tier_distinct" and batch_index % 2 == 0:
                previous[eid] = set(chosen)
        yield selected
