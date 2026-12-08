"""Combined Track: Synergy of HierFL (Track A) + WAN Compression (Track B) + Anti-Drift (Track C).

Integrates best verified ideas from the three tracks for unified ablation & final evaluation.
"""

from __future__ import annotations

import numpy as np
import torch

from core.local_train import local_sgd_steps, weighted_average
from core.model import build_model, clone_state
from core.network import dense_bytes, sparse_bytes
from core.runner import RunContext
from tracks.track_b_compression import _flatten_state, _topk_compress, _unflatten_like


def run_combined(
    ctx: RunContext,
    clients_per_edge: int = 2,
    edge_rounds_per_cloud: int = 3,
    local_steps: int = 10,
    topk_ratio: float = 0.15,
    value_bits: int = 16,
    server_momentum: float = 0.7,
    prox_mu: float = 0.03,
    momentum_mode: str = "heavy_ball",
    cloud_downlink_bits: int = 32,
    lan_bits: int = 32,
) -> torch.nn.Module:
    if momentum_mode not in {"heavy_ball", "aligned"}:
        raise ValueError("momentum_mode must be heavy_ball or aligned")
    if cloud_downlink_bits not in {16, 32}:
        raise ValueError("cloud_downlink_bits must be 16 or 32")
    if lan_bits not in {16, 32}:
        raise ValueError("lan_bits must be 16 or 32")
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

    template = global_model.state_dict()
    total_params = sum(int(v.numel()) for v in template.values())
    lan_model_bytes = dense_bytes(template, bits=lan_bits)
    cloud_downlink_bytes = dense_bytes(template, bits=cloud_downlink_bits)
    k_nonzero = max(1, min(total_params, int(round(total_params * topk_ratio))))
    wan_up_bytes = sparse_bytes(k_nonzero, total_params, value_bits=value_bits)

    edge_states = {eid: clone_state(template) for eid in edge_ids}
    edge_residuals = {eid: torch.zeros(total_params, dtype=torch.float32) for eid in edge_ids}
    server_velocity = torch.zeros(total_params, dtype=torch.float32)
    ctx.record_checkpoint(global_model)

    while True:
        edge_weights = {eid: 0.0 for eid in edge_ids}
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
                    up_bytes[cid] = lan_model_bytes

            if not ctx.accountant.charge_edge_round(steps_map, lan_model_bytes, up_bytes):
                return global_model

            for eid, chosen in selected_by_edge.items():
                anchor = downlink_state(edge_states[eid], lan_bits)
                updates, weights = [], []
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
                    # Quantize the paid client upload before edge aggregation.
                    updates.append(downlink_state(st, lan_bits))
                    w = float(len(ctx.client_train[cid][1]))
                    weights.append(w)
                    edge_weights[eid] += w
                edge_states[eid] = weighted_average(updates, weights)

        # Compressed Edge -> Cloud WAN sync + Error Feedback + Server Momentum
        if not ctx.accountant.charge_edge_to_cloud_sync(
            edge_ids, cloud_downlink_bytes, {eid: wan_up_bytes for eid in edge_ids}
        ):
            break

        old_global_state = clone_state(global_model.state_dict())
        old_flat = _flatten_state(old_global_state)
        agg_delta = torch.zeros(total_params, dtype=torch.float32)
        total_w = 0.0

        for eid in edge_ids:
            delta = _flatten_state(edge_states[eid]) - old_flat + edge_residuals[eid]
            sent, _ = _topk_compress(delta, topk_ratio, value_bits=value_bits)
            edge_residuals[eid] = delta - sent
            w = max(1.0, edge_weights[eid])
            agg_delta.add_(sent, alpha=w)
            total_w += w

        avg_delta = agg_delta / max(1.0, total_w)
        momentum_weight = server_momentum
        if momentum_mode == "aligned":
            momentum_weight *= positive_alignment(server_velocity, avg_delta)
        server_velocity.mul_(momentum_weight).add_(avg_delta)
        new_flat = old_flat + server_velocity
        new_global = _unflatten_like(new_flat, old_global_state)

        global_model.load_state_dict(new_global)
        broadcast_state = downlink_state(new_global, cloud_downlink_bits)
        for eid in edge_ids:
            edge_states[eid] = clone_state(broadcast_state)
        ctx.record_checkpoint(global_model)

    return global_model


def positive_alignment(velocity: torch.Tensor, update: torch.Tensor) -> float:
    """Retain historical momentum only in proportion to current directional agreement."""
    denominator = float(torch.linalg.vector_norm(velocity) * torch.linalg.vector_norm(update))
    if denominator == 0.0:
        return 0.0
    cosine = float(torch.dot(velocity, update)) / denominator
    return max(0.0, min(1.0, cosine))


def downlink_state(state: dict[str, torch.Tensor], bits: int) -> dict[str, torch.Tensor]:
    """Round-trip a paid model message through its actual wire precision."""
    if bits == 32:
        return clone_state(state)
    return {name: value.to(torch.float16).to(value.dtype) for name, value in state.items()}


def run_combined_aligned(ctx: RunContext) -> torch.nn.Module:
    return run_combined(ctx, momentum_mode="aligned")


def run_combined_fp16(ctx: RunContext) -> torch.nn.Module:
    return run_combined(ctx, cloud_downlink_bits=16)


def run_combined_stable(ctx: RunContext) -> torch.nn.Module:
    return run_combined(ctx, momentum_mode="aligned", cloud_downlink_bits=16)
