"""Client batches for hierarchical training, using only topology and system speeds."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np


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
    ranked = sampling in ("tier_local", "tier_aligned", "tier_flexible")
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
            if size != clients_per_edge * edge_rounds_per_cloud:
                raise ValueError("Tier scheduling requires one complete sweep per cloud sync")
            # Reproduce the same batch order locally without sending tier data.
            stream = eid if sampling == "tier_local" else 0
            batch_rngs[eid] = np.random.default_rng([seed, stream, 31])

    if sampling == "tier_flexible":
        # The j-th fastest simultaneous batch has to accommodate the j*k-th
        # fastest device at every edge. These limits depend only on the system.
        ordered = [sorted(multipliers[c] for c in edge_clients[eid]) for eid in edges]
        limits = [max(row[j - 1] for row in ordered)
                  for j in range(clients_per_edge, len(ordered[0]) + 1, clients_per_edge)]

    while True:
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
                    queues[eid] = groups.ravel().tolist()
                chosen = queues[eid][:k]
                del queues[eid][:k]
            selected[eid] = sorted(chosen)
        yield selected
