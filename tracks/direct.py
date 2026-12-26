"""Synchronous cloud-client controls using the same short steps and polar server as the gateway study."""

from __future__ import annotations

from copy import deepcopy

import torch

from core.local_train import LocalTrainer
from core.network import SAMPLE_COUNT_BYTES
from core.runner import RunContext
from tracks.quantization import LowRankUpload, block_bytes, broadcast_blocks, roundtrip_blocks
from tracks.scheduling import client_batches
from tracks.server_direction import matrix_direction
from tracks.temporal_average import TailAverage
from tracks.track_b_compression import _flatten_state, _unflatten_like


def run_direct(
    ctx: RunContext,
    clients_per_edge: int,
    downlink_bits: int = 4,
    client_rank: int | None = None,
    error_feedback: bool = False,
    ema_updates: float | None = None,
    diagnostics: list[dict] | None = None,
) -> torch.nn.Module:
    """Use the physical sites as sampling strata only. Every device pays WAN rates."""
    model = deepcopy(ctx.initial_model)
    average = TailAverage(model, 0.0)
    trainer = LocalTrainer(ctx.initial_model, ctx.cfg, prox_mu=0.03)
    clients = sorted(ctx.client_train)
    template = model.state_dict()
    flat = _flatten_state(template)
    received = dict.fromkeys(clients, flat)
    if error_feedback:
        residuals = dict.fromkeys(clients, torch.zeros_like(flat))
    velocity = torch.zeros_like(flat)
    down_size = block_bytes(flat.numel(), downlink_bits)
    codec = LowRankUpload(template, client_rank) if client_rank else None
    up_size = codec.size if codec else block_bytes(flat.numel(), 4)
    meter = ctx.accountant
    rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in clients}
    sweep = len(clients) // (len(ctx.edge_clients) * clients_per_edge)
    schedule = client_batches(
        ctx.edge_clients, meter.client_multipliers, seed=ctx.seed, sampling="tier_aligned",
        clients_per_edge=clients_per_edge, edge_rounds_per_cloud=sweep,
    )
    output = model
    ctx.record_checkpoint(output)
    for groups in schedule:
        selected = sorted(cid for group in groups.values() for cid in group)
        if not meter.charge_direct_cloud_round(
            dict.fromkeys(selected, 4), down_size, dict.fromkeys(selected, up_size + SAMPLE_COUNT_BYTES),
        ):
            break

        broadcast_blocks(flat, selected, received, downlink_bits, down_size, "delta")
        delta_sum = torch.zeros_like(flat)
        samples = 0
        for cid in selected:
            data = ctx.client_train[cid]
            anchor = _unflatten_like(received[cid], template)
            state = trainer.train(anchor, data, 4, rngs[cid])
            delta = _flatten_state(state) - received[cid]
            if error_feedback:
                delta = delta + residuals[cid]
            update = codec.roundtrip(delta) if codec else roundtrip_blocks(delta, 4, up_size)
            if error_feedback:
                residuals[cid] = delta - update
            delta_sum.add_(update, alpha=len(data[1]))
            samples += len(data[1])

        # Convert four local steps to the same ten-step reference before momentum.
        velocity.mul_(0.7).add_(delta_sum, alpha=2.5 / samples)
        scale = min(1.0, 2.0 * meter.remaining_time_s / meter.time_budget_s)
        flat = flat + scale * matrix_direction(velocity, template, "polar")
        model.load_state_dict(_unflatten_like(flat, template))
        if ema_updates is None:
            weight = 1 - 0.5 ** (len(selected) / len(clients))
        else:
            weight = average.normalized_weight(ema_updates)
        output = average.observe(model, meter.total_time_s, weight=weight)
        if diagnostics is not None:
            diagnostics.append({
                "cloud_sync": meter.cloud_syncs, "time_s": meter.total_time_s,
                "clients": selected, "local_steps_so_far": meter.total_local_steps,
                "wan_bytes_so_far": meter.wan_bytes, "server_step_scale": scale,
            })
        ctx.record_checkpoint(output)
    return output
