"""Hierarchical fusion reference with explicit, reproducible mechanism ablations.

Default arguments preserve the inherited combined method.
"""

from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch

from core.local_train import local_sgd_steps, weighted_average
from core.model import build_model, clone_state
from core.network import dense_bytes, sparse_bytes
from core.runner import RunContext
from tracks.scheduling import client_batches
from tracks.server_direction import matrix_direction
from tracks.track_b_compression import _flatten_state, _topk_compress, _unflatten_like
from tracks.quantization import (
    pack_dense_int4, pack_dense_int8, unpack_dense_int4, unpack_dense_int8,
)

SHORT_SYNC_OPTIONS = {"local_step_policy": "short", "decay_server_step": True}
FULL_SYNC_OPTIONS = {**SHORT_SYNC_OPTIONS, "clients_per_edge": 6, "edge_rounds_per_cloud": 1}
COMPACT_OPTIONS = {**SHORT_SYNC_OPTIONS, "compact_dense_links": True}
COMPACT_CYCLE_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "cycle"}
ALIGNED_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "tier_aligned"}
ALIGNED_POLAR_OPTIONS = {**ALIGNED_OPTIONS, "matrix_mode": "polar"}
FLEXIBLE_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "tier_flexible"}


def _roundtrip_int8(
    vector: torch.Tensor, template: dict, charged_bytes: int, *, fp32_wire: bool = False
) -> torch.Tensor:
    payload = pack_dense_int8(vector, template)
    decoded = unpack_dense_int8(payload, template)
    if fp32_wire:
        # Rounding-only ablation: transmit the rounded values as full float32
        # messages so that the baseline schedule and communication costs apply.
        payload = decoded.numpy().tobytes()
        decoded = torch.from_numpy(np.frombuffer(payload, dtype=np.float32).copy())
    if len(payload) != charged_bytes:
        raise RuntimeError("Encoded bytes differ from charged bytes")
    return decoded


def _roundtrip_int4(
    vector: torch.Tensor, template: dict, charged_bytes: int, *, full_frame: bool
) -> torch.Tensor:
    payload = pack_dense_int4(vector, template, frame_bytes=charged_bytes if full_frame else None)
    if len(payload) != charged_bytes:
        raise RuntimeError("Encoded bytes differ from charged bytes")
    # The receiver knows the packed content length from the model shape.
    content_size = dense_bytes(template, bits=4) if full_frame else charged_bytes
    return unpack_dense_int4(payload[:content_size], template)


def run_combined(
    ctx: RunContext,
    clients_per_edge: int = 2,
    edge_rounds_per_cloud: int = 3,
    local_steps: int = 10,
    topk_ratio: float = 0.15,
    value_bits: int = 16,
    server_momentum: float = 0.7,
    prox_mu: float = 0.03,
    client_sampling: str = "uniform",
    uplink_format: str = "topk",
    average_from_fraction: float | None = None,
    decay_server_step: bool = False,
    local_step_policy: str = "fixed",
    diagnostics: list[dict] | None = None,
    defer_edge_update: bool = False,
    compact_dense_links: bool = False,
    rounding_only: bool = False,
    weight_batch_deltas: bool = False,
    compensate_at_uplink: bool = False,
    nesterov_server: bool = False,
    matrix_mode: str | None = None,
    downlink_delta4: bool = False,
    wan4_full_frame: bool = False,
) -> torch.nn.Module:
    if compensate_at_uplink and (
        local_step_policy != "short" or not compact_dense_links
        or weight_batch_deltas or defer_edge_update
    ):
        raise ValueError("Uplink compensation requires equal short steps and sequential compact updates")
    if weight_batch_deltas and defer_edge_update:
        raise ValueError("Batch deltas require sequential edge updates")
    if defer_edge_update and client_sampling in ("speed_batches", "shuffled_slots"):
        raise ValueError("An edge may be idle in the final batch of a speed sweep")
    if rounding_only and not compact_dense_links:
        raise ValueError("rounding_only applies to the compact dense-link codec")
    if uplink_format not in ("topk", "dense_int8", "dense_int4"):
        raise ValueError("Unknown WAN uplink format")
    if average_from_fraction is not None and not 0 <= average_from_fraction < 1:
        raise ValueError("average_from_fraction must be in [0, 1)")
    if local_step_policy not in ("fixed", "matched_time", "short"):
        raise ValueError("local_step_policy must be 'fixed', 'matched_time' or 'short'")
    tr_cfg = ctx.cfg["training"]
    lr = float(tr_cfg["lr"])
    batch_size = int(tr_cfg["batch_size"])
    num_classes = int(ctx.cfg["model"]["num_classes"])

    global_model = build_model(num_classes=num_classes)
    global_model.load_state_dict(clone_state(ctx.initial_model.state_dict()))
    local_model = build_model(num_classes=num_classes)

    edge_ids = sorted(ctx.edge_clients.keys())
    client_ids = sorted(ctx.client_train.keys())
    schedule = client_batches(
        ctx.edge_clients, ctx.accountant.client_multipliers, seed=ctx.seed,
        sampling=client_sampling, clients_per_edge=clients_per_edge,
        edge_rounds_per_cloud=edge_rounds_per_cloud,
    )
    client_rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in client_ids}
    client_steps = {cid: local_steps for cid in client_ids}
    if local_step_policy != "fixed":
        speeds = ctx.accountant.client_multipliers
        reference_speed = float(np.median(list(speeds.values())))
        client_steps = {
            cid: max(1, min(
                ctx.accountant.max_local_steps_per_sync,
                int(local_steps * reference_speed / speeds[cid]),
            ))
            for cid in client_ids
        }
        if local_step_policy == "short":
            shortest = min(client_steps.values())
            client_steps = {cid: shortest for cid in client_ids}

    template = global_model.state_dict()
    total_params = sum(int(v.numel()) for v in template.values())
    wire_bits = 8 if compact_dense_links and not rounding_only else 32
    dense_model_bytes = dense_bytes(template, bits=wire_bits)

    def transmit_dense(vector: torch.Tensor) -> torch.Tensor:
        return _roundtrip_int8(vector, template, dense_model_bytes, fp32_wire=rounding_only)

    k_nonzero = max(1, min(total_params, int(round(total_params * topk_ratio))))
    wan_down_bytes = dense_model_bytes
    if downlink_delta4 and not wan4_full_frame:
        wan_down_bytes = dense_bytes(template, bits=4)
    if uplink_format == "topk" or (uplink_format == "dense_int4" and wan4_full_frame):
        wan_up_bytes = sparse_bytes(k_nonzero, total_params, value_bits=value_bits)
    else:
        wan_up_bytes = dense_bytes(template, bits=4 if uplink_format == "dense_int4" else 8)

    edge_states = {eid: clone_state(template) for eid in edge_ids}
    broadcast_flat = _flatten_state(template)
    edge_residuals = {eid: torch.zeros(total_params, dtype=torch.float32) for eid in edge_ids}
    server_velocity = torch.zeros(total_params, dtype=torch.float32)
    output_model = global_model
    averaged_flat = None
    average_count = 0
    ctx.record_checkpoint(global_model)

    while True:
        edge_weights = {eid: 0.0 for eid in edge_ids}
        if weight_batch_deltas:
            weighted_deltas = {eid: torch.zeros_like(broadcast_flat) for eid in edge_ids}
        cycle_clients = set()
        pending = {eid: [] for eid in edge_ids}
        for batch in range(edge_rounds_per_cloud):
            steps_map: dict[int, int] = {}
            up_bytes: dict[int, int] = {}
            selected_by_edge = next(schedule)
            for chosen in selected_by_edge.values():
                cycle_clients.update(chosen)
                for cid in chosen:
                    steps_map[cid] = client_steps[cid]
                    up_bytes[cid] = dense_model_bytes

            if not ctx.accountant.charge_edge_round(steps_map, dense_model_bytes, up_bytes):
                return output_model

            for eid, chosen in selected_by_edge.items():
                edge_model = edge_states[eid]
                if compact_dense_links:
                    received = transmit_dense(_flatten_state(edge_model))
                    anchor = _unflatten_like(received, template)
                else:
                    anchor = edge_model
                for cid in chosen:
                    local_model.load_state_dict(anchor)
                    st = local_sgd_steps(
                        local_model,
                        ctx.client_train[cid],
                        steps=steps_map[cid],
                        lr=lr,
                        batch_size=batch_size,
                        rng=client_rngs[cid],
                        prox_mu=prox_mu,
                        anchor_state=anchor,
                    )
                    if compact_dense_links:
                        # The client sees only the decoded LAN model. The edge
                        # adds the paid, decoded delta to its own unrounded state.
                        delta = _flatten_state(st) - received
                        decoded = transmit_dense(delta)
                        scale = 1.0 if compensate_at_uplink else local_steps / steps_map[cid]
                        st = _unflatten_like(_flatten_state(edge_model) + scale * decoded, template)
                    elif steps_map[cid] != local_steps:
                        # Keep a common first-order update scale when devices do
                        # different amounts of work; sizes still weight clients.
                        scale = local_steps / steps_map[cid]
                        st = {
                            name: anchor[name] + scale * (value - anchor[name])
                            for name, value in st.items()
                        }
                    w = float(len(ctx.client_train[cid][1]))
                    pending[eid].append((cid, st, w))
                    edge_weights[eid] += w
                if defer_edge_update and batch + 1 < edge_rounds_per_cloud:
                    continue
                # Fixed client order makes a deferred sweep equivalent to one
                # parallel batch before the time-based server schedules diverge.
                if defer_edge_update:
                    pending[eid].sort(key=lambda entry: entry[0])
                updates = [st for _, st, _ in pending[eid]]
                weights = [weight for _, _, weight in pending[eid]]
                edge_states[eid] = weighted_average(updates, weights)
                if weight_batch_deltas:
                    # Keep the original intermediate model for the next pair.
                    # The edge already knows the sizes of these paid uploads.
                    change = _flatten_state(edge_states[eid]) - _flatten_state(edge_model)
                    weighted_deltas[eid].add_(change, alpha=sum(weights))
                pending[eid].clear()

        # Compressed Edge -> Cloud WAN sync + Error Feedback + Server Momentum
        if not ctx.accountant.charge_edge_to_cloud_sync(
            edge_ids, wan_down_bytes, {eid: wan_up_bytes for eid in edge_ids}
        ):
            break

        old_global_state = clone_state(global_model.state_dict())
        old_flat = _flatten_state(old_global_state)
        agg_delta = torch.zeros(total_params, dtype=torch.float32)
        total_w = 0.0
        int4_wall_s = 0.0

        for eid in edge_ids:
            # The edge can subtract only the model it actually received.
            if weight_batch_deltas:
                # Preserve the scale of a sum of sequential batch updates.
                delta = weighted_deltas[eid] * (edge_rounds_per_cloud / edge_weights[eid])
                delta = delta + edge_residuals[eid]
            else:
                delta = _flatten_state(edge_states[eid]) - broadcast_flat
                if compensate_at_uplink:
                    # Short steps are equal across clients. Rescale this sweep
                    # exactly once, leaving last round's residual untouched.
                    delta.mul_(local_steps / shortest)
                delta = delta + edge_residuals[eid]
            if uplink_format == "dense_int8":
                sent = _roundtrip_int8(delta, template, wan_up_bytes)
            elif uplink_format == "dense_int4":
                started = perf_counter()
                sent = _roundtrip_int4(delta, template, wan_up_bytes, full_frame=wan4_full_frame)
                int4_wall_s += perf_counter() - started
            else:
                sent, _ = _topk_compress(delta, topk_ratio, value_bits=value_bits)
            edge_residuals[eid] = delta - sent
            w = max(1.0, edge_weights[eid])
            agg_delta.add_(sent, alpha=w)
            total_w += w

        avg_delta = agg_delta / max(1.0, total_w)
        if diagnostics is not None:
            delta_norm = float(torch.linalg.vector_norm(avg_delta))
            velocity_norm = float(torch.linalg.vector_norm(server_velocity))
            cosine = (
                float(torch.dot(avg_delta, server_velocity)) / (delta_norm * velocity_norm)
                if delta_norm > 0 and velocity_norm > 0 else None
            )
            diagnostics.append({
                "cloud_sync": ctx.accountant.cloud_syncs,
                "time_s": ctx.accountant.total_time_s,
                "unique_clients": len(cycle_clients),
                "local_steps_so_far": ctx.accountant.total_local_steps,
                "lan_bytes_so_far": ctx.accountant.lan_bytes,
                "wan_bytes_so_far": ctx.accountant.wan_bytes,
                "delta_norm": delta_norm,
                "velocity_norm": velocity_norm,
                "delta_velocity_cosine": cosine,
            })
        server_velocity.mul_(server_momentum).add_(avg_delta)
        server_step_scale = (
            min(1.0, 2.0 * ctx.accountant.remaining_time_s / ctx.accountant.time_budget_s)
            if decay_server_step else 1.0
        )
        direction = avg_delta + server_momentum * server_velocity if nesterov_server else server_velocity
        if matrix_mode is not None:
            started = perf_counter()
            direction = matrix_direction(
                direction, template, matrix_mode, diagnostics[-1] if diagnostics is not None else None
            )
            if diagnostics is not None:
                diagnostics[-1]["matrix_wall_s"] = perf_counter() - started
        new_flat = old_flat + server_step_scale * direction
        new_global = _unflatten_like(new_flat, old_global_state)

        global_model.load_state_dict(new_global)
        if downlink_delta4:
            # Both endpoints know the previous decoded broadcast. Subtracting
            # that anchor also carries forward the last downlink's rounding error.
            started = perf_counter()
            change = _roundtrip_int4(
                new_flat - broadcast_flat, template, wan_down_bytes, full_frame=wan4_full_frame
            )
            broadcast_flat = broadcast_flat + change
            int4_wall_s += perf_counter() - started
        else:
            broadcast_flat = transmit_dense(new_flat) if compact_dense_links else new_flat
        if diagnostics is not None and (downlink_delta4 or uplink_format == "dense_int4"):
            diagnostics[-1]["int4_wall_s"] = int4_wall_s
        broadcast = _unflatten_like(broadcast_flat, template)
        for eid in edge_ids:
            edge_states[eid] = clone_state(broadcast)

        # The training trajectory and transmitted models stay unchanged. Average
        # already-received cloud states for evaluation after a fixed time fraction.
        if (
            average_from_fraction is not None
            and ctx.accountant.total_time_s >= average_from_fraction * ctx.accountant.time_budget_s
        ):
            average_count += 1
            if averaged_flat is None:
                averaged_flat = new_flat.clone()
                output_model = deepcopy(global_model)
            else:
                averaged_flat.add_(new_flat - averaged_flat, alpha=1.0 / average_count)
            output_model.load_state_dict(_unflatten_like(averaged_flat, new_global))
        if diagnostics is not None:
            diagnostics[-1]["output_average_count"] = average_count
            diagnostics[-1]["server_step_scale"] = server_step_scale
        ctx.record_checkpoint(output_model)

    return output_model
