"""Track C: Strong Non-IID Anti-Drift & Server-Side Adaptive Optimization (AI-Loop editable).

Starter implementation:
- FedAvgM (Server-side Nesterov/heavy-ball momentum) + local FedProx regularization.
- Zero extra WAN communication bytes compared to FedAvg.

AI-Loop exploration ideas:
- FedAdam / FedYogi server-side adaptive optimizers
- FedDyn dynamic regularization or FedNova normalized averaging
- Classifier head calibration / cosine LR decay / gradient clipping under alpha=0.1
"""

from __future__ import annotations

import numpy as np
import torch

from core.local_train import LocalTrainer
from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, dense_bytes
from core.runner import RunContext


def run_track_c_antidrift(
    ctx: RunContext,
    server_momentum: float = 0.7,
    server_lr: float = 1.0,
    prox_mu: float = 0.05,
) -> torch.nn.Module:
    tr_cfg = ctx.cfg["training"]
    k_clients = int(tr_cfg["clients_per_round"])
    local_steps = int(tr_cfg["local_steps"])
    num_classes = int(ctx.cfg["model"]["num_classes"])

    global_model = build_model(num_classes=num_classes)
    global_model.load_state_dict(clone_state(ctx.initial_model.state_dict()))
    trainer = LocalTrainer(ctx.initial_model, ctx.cfg, prox_mu)

    client_ids = sorted(ctx.client_train.keys())
    select_rng = np.random.default_rng(ctx.seed * 31 + 7)
    client_rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in client_ids}

    model_bytes = dense_bytes(global_model.state_dict(), bits=32)
    velocity = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in global_model.state_dict().items()}
    ctx.record_checkpoint(global_model)

    while True:
        selected = sorted(select_rng.choice(client_ids, size=k_clients, replace=False).tolist())
        steps_map = {cid: local_steps for cid in selected}
        up_bytes = dict.fromkeys(selected, model_bytes + SAMPLE_COUNT_BYTES)
        if not ctx.accountant.charge_direct_cloud_round(steps_map, model_bytes, up_bytes):
            break

        old_state = clone_state(global_model.state_dict())
        avg_delta = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in old_state.items()}
        total_w = 0.0

        for cid in selected:
            new_state = trainer.train(old_state, ctx.client_train[cid], local_steps, client_rngs[cid])
            w = float(len(ctx.client_train[cid][1]))
            total_w += w
            for k in old_state:
                avg_delta[k].add_((new_state[k] - old_state[k]).to(torch.float32), alpha=w)

        new_global: dict[str, torch.Tensor] = {}
        for k in old_state:
            delta_k = avg_delta[k] / max(1.0, total_w)
            velocity[k].mul_(server_momentum).add_(delta_k)
            new_global[k] = (old_state[k].to(torch.float32) + server_lr * velocity[k]).to(old_state[k].dtype)

        global_model.load_state_dict(new_global)
        ctx.record_checkpoint(global_model)

    return global_model
