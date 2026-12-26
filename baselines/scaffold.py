"""Standard 2-tier Cloud-Client SCAFFOLD Option II baseline (Karimireddy et al., 2020; READ-ONLY)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from core.model import build_model, clone_state
from core.network import dense_bytes
from core.runner import RunContext


def run_scaffold(ctx: RunContext) -> torch.nn.Module:
    tr_cfg = ctx.cfg["training"]
    k_clients = int(tr_cfg["clients_per_round"])
    local_steps = int(tr_cfg["local_steps"])
    lr = float(tr_cfg["lr"])
    batch_size = int(tr_cfg["batch_size"])
    num_classes = int(ctx.cfg["model"]["num_classes"])

    global_model = build_model(num_classes=num_classes)
    global_model.load_state_dict(clone_state(ctx.initial_model.state_dict()))
    device = ctx.cfg.get("device", "cpu")
    local_model = build_model(num_classes=num_classes).to(device)

    client_ids = sorted(ctx.client_train.keys())
    num_clients = len(client_ids)
    select_rng = np.random.default_rng(ctx.seed * 31 + 7)
    client_rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in client_ids}

    zero_state = {k: torch.zeros_like(v) for k, v in global_model.state_dict().items()}
    server_c = clone_state(zero_state)
    client_c = {cid: clone_state(zero_state) for cid in client_ids}

    # SCAFFOLD transmits both model weights and control variate (2x dense bytes each way)
    model_bytes = dense_bytes(global_model.state_dict(), bits=32)
    down_bytes = 2 * model_bytes
    up_bytes_each = 2 * model_bytes
    ctx.record_checkpoint(global_model)

    while True:
        selected = sorted(select_rng.choice(client_ids, size=k_clients, replace=False).tolist())
        steps_map = {cid: local_steps for cid in selected}
        up_bytes = {cid: up_bytes_each for cid in selected}
        if not ctx.accountant.charge_direct_cloud_round(steps_map, down_bytes, up_bytes):
            break

        old_state = clone_state(global_model.state_dict())
        sum_delta_y = clone_state(zero_state)
        sum_delta_c = clone_state(zero_state)

        control = {k: v.to(device) for k, v in server_c.items()}
        for cid in selected:
            local_model.load_state_dict(old_state)
            local_model.train()
            x_data, y_data = ctx.client_train[cid]
            n = len(y_data)
            ci = client_c[cid]

            local_control = {k: v.to(device) for k, v in ci.items()}
            indices = torch.randint(n, (local_steps, min(batch_size, n)), generator=client_rngs[cid])
            for xb, yb in zip(x_data[indices].to(device), y_data[indices].to(device)):
                local_model.zero_grad(set_to_none=True)
                loss = F.cross_entropy(local_model(xb), yb)
                loss.backward()
                with torch.no_grad():
                    for name, param in local_model.named_parameters():
                        if param.grad is not None:
                            param.sub_(lr * (param.grad + control[name] - local_control[name]))

            new_state = {k: v.cpu() for k, v in local_model.state_dict().items()}
            scale = 1.0 / (local_steps * lr)
            for k in old_state:
                dy = new_state[k] - old_state[k]
                new_ci = ci[k] - server_c[k] - dy * scale
                dc = new_ci - ci[k]
                ci[k] = new_ci
                sum_delta_y[k].add_(dy)
                sum_delta_c[k].add_(dc)

        updated_global = {}
        for k in old_state:
            updated_global[k] = old_state[k] + sum_delta_y[k] / float(k_clients)
            server_c[k].add_(sum_delta_c[k] / float(num_clients))

        global_model.load_state_dict(updated_global)
        ctx.record_checkpoint(global_model)

    return global_model
