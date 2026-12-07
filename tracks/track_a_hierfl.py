"""Track A: Cloud-Edge-End Hierarchical Federated Learning (AI-Loop editable).

Starter implementation:
- 4 edge servers each sample 2 local clients per edge round over fast LAN.
- Every `edge_rounds_per_cloud` (default 3) edge rounds, all 4 edges synchronize with Cloud over WAN.

AI-Loop exploration ideas:
- Tune/adapt `edge_rounds_per_cloud` over training progress
- Heterogeneity-aware local steps (avoid slow 6x client straggler bottleneck)
- Edge-level FedProx / staleness-aware client selection within each edge
"""

from __future__ import annotations

import numpy as np
import torch

from core.local_train import local_sgd_steps, weighted_average
from core.model import build_model, clone_state
from core.network import dense_bytes
from core.runner import RunContext


def run_track_a_hierfl(
    ctx: RunContext,
    clients_per_edge: int = 2,
    edge_rounds_per_cloud: int = 3,
    local_steps: int = 10,
    prox_mu: float = 0.02,
) -> torch.nn.Module:
    tr_cfg = ctx.cfg["training"]
    lr = float(tr_cfg["lr"])
    batch_size = int(tr_cfg["batch_size"])
    num_classes = int(ctx.cfg["model"]["num_classes"])

    global_model = build_model(num_classes=num_classes)
    global_model.load_state_dict(clone_state(ctx.initial_model.state_dict()))
    local_model = build_model(num_classes=num_classes)

    edge_ids = sorted(ctx.edge_clients.keys())
    client_ids = sorted(ctx.client_train.keys())
    select_rng = np.random.default_rng(ctx.seed * 31 + 7)
    client_rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in client_ids}

    model_bytes = dense_bytes(global_model.state_dict(), bits=32)
    edge_states = {eid: clone_state(global_model.state_dict()) for eid in edge_ids}
    ctx.record_checkpoint(global_model)

    while True:
        completed_any_edge_round = False
        edge_data_weights = {eid: 0.0 for eid in edge_ids}

        for _ in range(edge_rounds_per_cloud):
            steps_map: dict[int, int] = {}
            up_bytes: dict[int, int] = {}
            selected_by_edge: dict[int, list[int]] = {}

            for eid in edge_ids:
                pool = ctx.edge_clients[eid]
                chosen = sorted(
                    select_rng.choice(pool, size=min(clients_per_edge, len(pool)), replace=False).tolist()
                )
                selected_by_edge[eid] = chosen
                for cid in chosen:
                    steps_map[cid] = local_steps
                    up_bytes[cid] = model_bytes

            if not ctx.accountant.charge_edge_round(steps_map, model_bytes, up_bytes):
                return global_model

            completed_any_edge_round = True
            for eid, chosen in selected_by_edge.items():
                anchor = edge_states[eid]
                updates = []
                weights = []
                for cid in chosen:
                    local_model.load_state_dict(anchor)
                    st = local_sgd_steps(
                        local_model,
                        ctx.client_train[cid],
                        steps=local_steps,
                        lr=lr,
                        batch_size=batch_size,
                        rng=client_rngs[cid],
                        prox_mu=prox_mu,
                        anchor_state=anchor,
                    )
                    updates.append(st)
                    w = float(len(ctx.client_train[cid][1]))
                    weights.append(w)
                    edge_data_weights[eid] += w
                edge_states[eid] = weighted_average(updates, weights)

        if not completed_any_edge_round:
            break

        # Edge <-> Cloud WAN synchronization (upload edge models + broadcast new global model)
        up_edge_bytes = {eid: model_bytes for eid in edge_ids}
        if not ctx.accountant.charge_edge_to_cloud_sync(edge_ids, model_bytes, up_edge_bytes):
            break

        new_global = weighted_average(
            [edge_states[eid] for eid in edge_ids],
            [max(1.0, edge_data_weights[eid]) for eid in edge_ids],
        )
        global_model.load_state_dict(new_global)
        for eid in edge_ids:
            edge_states[eid] = clone_state(new_global)
        ctx.record_checkpoint(global_model)

    return global_model
