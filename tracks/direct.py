"""Direct cloud-client controls with synchronous or overlapped WAN exchanges."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import replace

import torch

from core.local_train import LocalTrainer
from core.network import BudgetAccountant, SAMPLE_COUNT_BYTES
from core.runner import RunContext
from tracks.quantization import ClientUpload, block_bytes, broadcast_blocks, downlink_format
from tracks.scheduling import client_batches, remaining_fraction
from tracks.server_direction import matrix_direction
from tracks.temporal_average import TailAverage
from tracks.track_b_compression import _flatten_state, _unflatten_like


def direct_rounds(
    meter: BudgetAccountant, schedule, down_bytes: int, up_bytes: int, *, pipeline: bool,
    wan_budget_bytes: int | None = None, total_budget_bytes: int | None = None, local_steps: int = 4,
    visit_budget: int | None = None,
):
    """Reserve client groups in order and return the version lag of each completed upload."""
    empty = replace(meter, client_participations={})
    # Every byte goes through the WAN in a direct deployment.
    limits = (wan_budget_bytes, total_budget_bytes)
    byte_limit = min((n for n in limits if n is not None), default=None)
    available = dict.fromkeys(meter.client_multipliers, 0.0)
    arrivals = deque()
    down_free = up_free = 0.0
    for groups in schedule:
        selected = sorted(cid for group in groups.values() for cid in group)
        if visit_budget is not None and meter.cloud_syncs * len(selected) >= visit_budget:
            return
        round_bytes = len(selected) * (down_bytes + up_bytes)
        if byte_limit is not None and meter.wan_bytes + round_bytes > byte_limit:
            return
        cost = replace(empty, client_participations={}) if pipeline else meter
        if not cost.charge_direct_cloud_round(
            dict.fromkeys(selected, local_steps), down_bytes, dict.fromkeys(selected, up_bytes),
        ):
            return
        if not pipeline:
            yield selected, 0
            continue

        # Preserve the sampling order on both shared links. A device may not
        # accept another model until its previous upload has reached the cloud.
        start = max(down_free, max(available[cid] for cid in selected))
        down_free = start + len(selected) * down_bytes * 8 / (meter.wan_downlink_mbps * 1e6)
        ready = down_free + meter.wan_rtt_s + cost.compute_time_s
        up_free = max(ready, up_free) + len(selected) * up_bytes * 8 / (meter.wan_uplink_mbps * 1e6)
        end = up_free + meter.wan_rtt_s
        if end > meter.time_budget_s + 1e-9:
            return

        while arrivals and arrivals[0] <= start:
            arrivals.popleft()
        lag = len(arrivals)
        arrivals.append(end)
        for cid in selected:
            available[cid] = end
        meter.record_completion(cost, end)
        yield selected, lag


def run_direct(
    ctx: RunContext,
    clients_per_edge: int,
    downlink_bits: int = 4,
    pack_trits: bool = False,
    client_rank: int | None = None,
    factor_bits: int = 8,
    error_feedback: bool = False,
    pipeline: bool = False,
    discount_stale: bool = False,
    ema_updates: float | None = None,
    diagnostics: list[dict] | None = None,
    local_steps: int = 4,
    scale_local_lr: bool = False,
    cloud_gain: float | None = None,
    client_sampling: str = "tier_aligned",
) -> torch.nn.Module:
    """Use the physical sites as sampling strata only. Every device pays WAN rates."""
    model = deepcopy(ctx.initial_model)
    average = TailAverage(model, 0.0)
    cfg = ctx.cfg
    reference_steps = local_steps
    if scale_local_lr:
        # Keep the cumulative client learning rate equal to the four-step visit.
        reference_steps = 4
        training = cfg["training"]
        lr = training["lr"] * reference_steps / local_steps
        cfg = {**cfg, "training": {**training, "lr": lr}}
    # Default to the ten-step reference. The fixed-gain control keeps the
    # four-step multiplier even when the visit has fewer SGD steps.
    base_gain = 10 / reference_steps if cloud_gain is None else cloud_gain
    trainer = LocalTrainer(ctx.initial_model, cfg, prox_mu=0.03)
    clients = sorted(ctx.client_train)
    template = model.state_dict()
    flat = _flatten_state(template)
    received = dict.fromkeys(clients, flat)
    velocity = torch.zeros_like(flat)
    wire = downlink_format(downlink_bits, pack_trits)
    down_size = block_bytes(flat.numel(), wire)
    upload = ClientUpload(template, rank=client_rank, factor_bits=factor_bits, error_feedback=error_feedback)
    meter = ctx.accountant
    rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in clients}
    sweep = len(clients) // (len(ctx.edge_clients) * clients_per_edge)
    schedule = client_batches(
        ctx.edge_clients, meter.client_multipliers, seed=ctx.seed, sampling=client_sampling,
        clients_per_edge=clients_per_edge, edge_rounds_per_cloud=sweep,
    )
    output = model
    ctx.record_checkpoint(output)
    history = deque([flat], maxlen=sweep)
    wan_budget = ctx.cfg["system"].get("wan_budget_bytes")
    total_budget = ctx.cfg["system"].get("total_budget_bytes")
    visit_budget = ctx.cfg["system"].get("visit_budget")
    rounds = direct_rounds(
        meter, schedule, down_size, upload.size + SAMPLE_COUNT_BYTES, pipeline=pipeline,
        wan_budget_bytes=wan_budget, total_budget_bytes=total_budget, local_steps=local_steps,
        visit_budget=visit_budget,
    )
    for selected, lag in rounds:
        # Disjoint in-flight groups bound the number of live versions by one sweep.
        broadcast_blocks(history[-lag - 1], selected, received, wire, down_size, "delta")
        delta_sum = torch.zeros_like(flat)
        samples = 0
        for cid in selected:
            data = ctx.client_train[cid]
            anchor = _unflatten_like(received[cid], template)
            state = trainer.train(anchor, data, local_steps, rngs[cid])
            delta = _flatten_state(state) - received[cid]
            update = upload.transmit(cid, delta)
            delta_sum.add_(update, alpha=len(data[1]))
            samples += len(data[1])

        gain = base_gain
        if discount_stale:
            gain /= 1 + lag
        velocity.mul_(0.7).add_(delta_sum, alpha=gain / samples)
        if visit_budget is None:
            remaining = remaining_fraction(meter, wan_budget, total_budget)
        else:
            # Match the gateway's midpoint annealing on completed visits.
            remaining = 1 - (meter.cloud_syncs - 0.5) * len(selected) / visit_budget
        scale = min(1.0, 2.0 * remaining)
        flat = flat + scale * matrix_direction(velocity, template, "polar")
        history.append(flat)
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
                "version_lag": lag,
                "wan_bytes_so_far": meter.wan_bytes, "server_step_scale": scale,
            })
        ctx.record_checkpoint(output)
    return output
