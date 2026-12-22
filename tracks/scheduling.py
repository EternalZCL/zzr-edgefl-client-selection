"""Client batches for hierarchical training, using only topology and system speeds."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np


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
    ranked = sampling in ("tier_local", "tier_aligned")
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
            stream = 0 if sampling == "tier_aligned" else eid
            batch_rngs[eid] = np.random.default_rng([seed, stream, 31])

    while True:
        selected = {}
        for eid in edges:
            pool = edge_clients[eid]
            k = min(clients_per_edge, len(pool))
            if sampling == "uniform":
                chosen = rng.choice(pool, size=k, replace=False).tolist()
            else:
                if not queues[eid]:
                    queue = rng.permutation(pool).tolist()
                    if ranked:
                        # Stable sort keeps a fresh random tie-break within each
                        # tier. Only the order of whole batches differs by arm.
                        queue.sort(key=multipliers.__getitem__)
                        groups = np.asarray(queue).reshape(-1, k)
                        queue = batch_rngs[eid].permutation(groups).ravel().tolist()
                    queues[eid] = queue
                chosen = queues[eid][:k]
                del queues[eid][:k]
            selected[eid] = sorted(chosen)
        yield selected
