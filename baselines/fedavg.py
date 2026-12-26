"""Standard 2-tier Cloud-Client FedAvg baseline (McMahan et al., AISTATS 2017; READ-ONLY)."""

from __future__ import annotations

import numpy as np
import torch

from core.local_train import local_sgd_steps, weighted_average
from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, dense_bytes
from core.runner import RunContext


def run_fedavg(ctx: RunContext, *, prox_mu: float = 0.0) -> torch.nn.Module:
    tr_cfg = ctx.cfg["training"]
    k_clients = int(tr_cfg["clients_per_round"])
    local_steps = int(tr_cfg["local_steps"])
    lr = float(tr_cfg["lr"])
    batch_size = int(tr_cfg["batch_size"])
    num_classes = int(ctx.cfg["model"]["num_classes"])

    global_model = build_model(num_classes=num_classes)
    global_model.load_state_dict(clone_state(ctx.initial_model.state_dict()))
    local_model = build_model(num_classes=num_classes)

    client_ids = sorted(ctx.client_train.keys())
    select_rng = np.random.default_rng(ctx.seed * 31 + 7)
    client_rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in client_ids}

    model_bytes = dense_bytes(global_model.state_dict(), bits=32)
    ctx.record_checkpoint(global_model)

    while True:
        selected = sorted(select_rng.choice(client_ids, size=k_clients, replace=False).tolist())
        steps_map = {cid: local_steps for cid in selected}
        up_bytes = dict.fromkeys(selected, model_bytes + SAMPLE_COUNT_BYTES)
        if not ctx.accountant.charge_direct_cloud_round(steps_map, model_bytes, up_bytes):
            break

        global_state = clone_state(global_model.state_dict())
        updates = []
        weights = []
        for cid in selected:
            local_model.load_state_dict(global_state)
            st = local_sgd_steps(
                local_model,
                ctx.client_train[cid],
                steps=local_steps,
                lr=lr,
                batch_size=batch_size,
                rng=client_rngs[cid],
                prox_mu=prox_mu,
                anchor_state=global_state,
            )
            updates.append(st)
            weights.append(float(len(ctx.client_train[cid][1])))

        global_model.load_state_dict(weighted_average(updates, weights))
        ctx.record_checkpoint(global_model)

    return global_model
