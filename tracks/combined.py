"""Hierarchical fusion reference with explicit, reproducible mechanism ablations.

Default arguments preserve the inherited combined method.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from core.local_train import LocalTrainer, weighted_average
from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, dense_bytes, sparse_bytes
from core.runner import RunContext
from tracks.scheduling import client_batches
from tracks.server_direction import matrix_direction, positive_alignment
from tracks.temporal_average import TailAverage
from tracks.track_b_compression import _flatten_state, _topk_compress, _unflatten_like
from tracks.quantization import BroadcastRelay, downlink_state, roundtrip_int4, roundtrip_int8

SHORT_SYNC_OPTIONS = {"local_step_policy": "short", "decay_server_step": True}
FULL_SYNC_OPTIONS = {**SHORT_SYNC_OPTIONS, "clients_per_edge": 6, "edge_rounds_per_cloud": 1}
COMPACT_OPTIONS = {**SHORT_SYNC_OPTIONS, "lan_bits": 8, "cloud_downlink_bits": 8}
COMPACT_CYCLE_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "cycle"}
ALIGNED_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "tier_aligned"}
ALIGNED_POLAR_OPTIONS = {**ALIGNED_OPTIONS, "matrix_mode": "polar"}
FLEXIBLE_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "tier_flexible"}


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
    lan_bits: int = 32,
    cloud_downlink_bits: int = 32,
    momentum_mode: str = "heavy_ball",
    rounding_only: bool = False,
    weight_batch_deltas: bool = False,
    compensate_at_uplink: bool = False,
    nesterov_server: bool = False,
    matrix_mode: str | None = None,
    wan4_full_frame: bool = False,
    mask_int4_uplink: bool = False,
    lan4: str | None = None,
    lan4_full_frame: bool = False,
    lan_error_feedback: bool = False,
) -> torch.nn.Module:
    if lan_bits not in (8, 16, 32) or cloud_downlink_bits not in (4, 8, 16, 32):
        raise ValueError("INT4 deltas are supported only over WAN, alongside INT8, FP16 or FP32")
    if momentum_mode not in ("heavy_ball", "aligned"):
        raise ValueError("momentum_mode must be heavy_ball or aligned")
    if compensate_at_uplink and (
        local_step_policy != "short" or lan_bits != 8 or defer_edge_update
    ):
        raise ValueError("Uplink compensation requires equal short steps and sequential compact updates")
    if rounding_only and (lan_bits != 8 or cloud_downlink_bits != 8):
        raise ValueError("rounding_only applies to the compact dense-link codec")
    if uplink_format not in ("topk", "dense_int8", "dense_int4"):
        raise ValueError("Unknown WAN uplink format")
    if mask_int4_uplink and uplink_format != "dense_int4":
        raise ValueError("The coordinate mask applies only to the INT4 uplink")
    if lan4 not in (None, "relay", "upload", "both"):
        raise ValueError("Unknown four-bit LAN mode")
    if lan4 and (lan_bits != 8 or rounding_only):
        raise ValueError("The four-bit LAN study starts from the INT8 client links")
    relay_down = lan4 in ("relay", "both")
    client_up4 = lan4 in ("upload", "both")
    if lan_error_feedback and not client_up4:
        raise ValueError("Client error feedback requires four-bit client uploads")
    if relay_down and (
        cloud_downlink_bits != 4 or wan4_full_frame or not defer_edge_update
        or client_sampling not in ("tier_aligned", "speed_batches")
    ):
        raise ValueError("A relay requires a compact INT4 broadcast and one visit per device at a common origin")
    if average_from_fraction is not None and not 0 <= average_from_fraction < 1:
        raise ValueError("average_from_fraction must be in [0, 1)")
    if local_step_policy not in ("fixed", "matched_time", "short"):
        raise ValueError("local_step_policy must be 'fixed', 'matched_time' or 'short'")
    num_classes = int(ctx.cfg["model"]["num_classes"])

    global_model = build_model(num_classes=num_classes)
    global_model.load_state_dict(clone_state(ctx.initial_model.state_dict()))
    trainer = LocalTrainer(ctx.initial_model, ctx.cfg, prox_mu)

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
    lan_bytes = dense_bytes(template, 32 if rounding_only else lan_bits)
    lan_down = dense_bytes(template, 4) if relay_down and not lan4_full_frame else lan_bytes
    lan_up = dense_bytes(template, 4) if client_up4 and not lan4_full_frame else lan_bytes
    cloud_down_bytes = dense_bytes(template, 32 if rounding_only else cloud_downlink_bits)
    if cloud_downlink_bits == 4 and wan4_full_frame:
        cloud_down_bytes = dense_bytes(template, 8)
    k_nonzero = max(1, min(total_params, int(round(total_params * topk_ratio))))
    if uplink_format == "dense_int8":
        wan_up_bytes = dense_bytes(template, 8)
    elif uplink_format == "dense_int4" and not wan4_full_frame:
        wan_up_bytes = dense_bytes(template, 4)
    else:
        wan_up_bytes = sparse_bytes(k_nonzero, total_params, value_bits=value_bits)

    edge_states = {eid: clone_state(template) for eid in edge_ids}
    broadcast_flat = _flatten_state(template)
    lan_codec_time = 0.0
    relay = None
    if relay_down:
        started = perf_counter()
        relay = BroadcastRelay(broadcast_flat, template)
        lan_codec_time += perf_counter() - started
    edge_residuals = {eid: torch.zeros(total_params, dtype=torch.float32) for eid in edge_ids}
    client_residuals = {}
    server_velocity = torch.zeros(total_params, dtype=torch.float32)
    output_model = global_model
    average = None
    if average_from_fraction is not None:
        average = TailAverage(global_model, average_from_fraction * ctx.accountant.time_budget_s)
    ctx.record_checkpoint(global_model)

    while True:
        # A relay always charges the original INT8 downlink for the first sweep.
        down_bytes = lan_bytes if relay is not None and relay.first else lan_down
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
                    up_bytes[cid] = lan_up + SAMPLE_COUNT_BYTES

            if not ctx.accountant.charge_edge_round(steps_map, down_bytes, up_bytes):
                if diagnostics and lan_codec_time:
                    diagnostics[-1]["tail_lan4_wall_s"] = lan_codec_time
                return output_model

            for eid, chosen in selected_by_edge.items():
                edge_model = edge_states[eid]
                if relay is None and lan_bits == 8:
                    received = roundtrip_int8(
                        _flatten_state(edge_model), template, lan_bytes, fp32_wire=rounding_only
                    )
                    anchor = _unflatten_like(received, template)
                elif lan_bits != 8:
                    anchor = downlink_state(edge_model, lan_bits)
                for cid in chosen:
                    if relay is not None:
                        started = perf_counter()
                        received = relay.receive(cid, down_bytes)
                        lan_codec_time += perf_counter() - started
                        anchor = _unflatten_like(received, template)
                    st = trainer.train(anchor, ctx.client_train[cid], steps_map[cid], client_rngs[cid])
                    count = len(ctx.client_train[cid][1])
                    if lan_bits == 8:
                        # The client sees only the decoded LAN model. The edge
                        # adds the paid, decoded delta to its own unrounded state.
                        delta = _flatten_state(st) - received
                        if client_up4:
                            started = perf_counter()
                            # Carry raw local error on this device, before any
                            # edge scaling or sample weighting.
                            if lan_error_feedback and cid in client_residuals:
                                delta = delta + client_residuals[cid]
                            decoded, count = roundtrip_int4(
                                delta, template, lan_up, padded=lan4_full_frame, sample_count=count
                            )
                            if lan_error_feedback:
                                client_residuals[cid] = delta - decoded
                            lan_codec_time += perf_counter() - started
                        else:
                            decoded = roundtrip_int8(delta, template, lan_bytes, fp32_wire=rounding_only)
                        scale = 1.0 if compensate_at_uplink else local_steps / steps_map[cid]
                        st = _unflatten_like(_flatten_state(edge_model) + scale * decoded, template)
                    else:
                        st = downlink_state(st, lan_bits)
                        if steps_map[cid] != local_steps:
                            scale = local_steps / steps_map[cid]
                            st = {
                                name: anchor[name] + scale * (value - anchor[name])
                                for name, value in st.items()
                            }
                    w = float(count)
                    pending[eid].append((cid, st, w))
                    edge_weights[eid] += w
            if defer_edge_update and batch + 1 < edge_rounds_per_cloud:
                continue
            # A full sweep can finish with an idle edge. Its earlier paid
            # updates still belong to this sync, with no extra LAN message.
            ready = edge_ids if defer_edge_update else selected_by_edge
            for eid in ready:
                # Fixed client order makes a deferred sweep equivalent to one
                # parallel batch before the time-based server schedules diverge.
                if defer_edge_update:
                    pending[eid].sort(key=lambda entry: entry[0])
                updates = [st for _, st, _ in pending[eid]]
                weights = [weight for _, _, weight in pending[eid]]
                edge_model = edge_states[eid]
                edge_states[eid] = weighted_average(updates, weights)
                if weight_batch_deltas:
                    # Keep the original intermediate model for the next pair.
                    # The edge already knows the sizes of these paid uploads.
                    change = _flatten_state(edge_states[eid]) - _flatten_state(edge_model)
                    weighted_deltas[eid].add_(change, alpha=sum(weights))
                pending[eid].clear()

        # Compressed Edge -> Cloud WAN sync + Error Feedback + Server Momentum
        if not ctx.accountant.charge_edge_to_cloud_sync(
            edge_ids, cloud_down_bytes, dict.fromkeys(edge_ids, wan_up_bytes + SAMPLE_COUNT_BYTES)
        ):
            if diagnostics and lan_codec_time:
                diagnostics[-1]["tail_lan4_wall_s"] = lan_codec_time
            break

        old_global_state = clone_state(global_model.state_dict())
        old_flat = _flatten_state(old_global_state)
        agg_delta = torch.zeros(total_params, dtype=torch.float32)
        total_w = 0.0
        int4_wall_s = 0.0
        nonzero = 0
        input_energy = residual_energy = 0.0

        for eid in edge_ids:
            # The edge can subtract only the model it actually received.
            if weight_batch_deltas:
                # A deferred sweep contributes a single observation weighted
                # by all clients. Keep the same sum scale as a sequential sweep.
                delta = weighted_deltas[eid] * (edge_rounds_per_cloud / edge_weights[eid])
            else:
                delta = _flatten_state(edge_states[eid]) - broadcast_flat
            if compensate_at_uplink:
                # Rescale this sweep exactly once, before adding last round's residual.
                delta.mul_(local_steps / shortest)
            delta = delta + edge_residuals[eid]
            weight = edge_weights[eid]
            if uplink_format == "dense_int8":
                sent = roundtrip_int8(delta, template, wan_up_bytes)
            elif uplink_format == "dense_int4":
                started = perf_counter()
                # Use the original FP32 magnitudes to select coordinates.
                # Zeros are physically encoded, and omitted values stay in
                # the residual of the original (unmasked) message.
                encoded = delta
                if mask_int4_uplink:
                    encoded, _ = _topk_compress(delta, topk_ratio, value_bits=32)
                sent, weight = roundtrip_int4(
                    encoded, template, wan_up_bytes, padded=wan4_full_frame, sample_count=int(weight)
                )
                int4_wall_s += perf_counter() - started
            else:
                sent, _ = _topk_compress(delta, topk_ratio, value_bits=value_bits)
            edge_residuals[eid] = delta - sent
            if diagnostics is not None:
                nonzero += int(torch.count_nonzero(sent))
                input_energy += float(torch.dot(delta, delta))
                error = edge_residuals[eid]
                residual_energy += float(torch.dot(error, error))
            w = max(1.0, weight)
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
                "uplink_nonzero_fraction": nonzero / (len(edge_ids) * total_params),
                "uplink_input_energy": input_energy,
                "uplink_residual_energy": residual_energy,
            })
        momentum = server_momentum
        if momentum_mode == "aligned":
            momentum *= positive_alignment(server_velocity, avg_delta)
        server_velocity.mul_(momentum).add_(avg_delta)
        server_step_scale = (
            min(1.0, 2.0 * ctx.accountant.remaining_time_s / ctx.accountant.time_budget_s)
            if decay_server_step else 1.0
        )
        direction = avg_delta + momentum * server_velocity if nesterov_server else server_velocity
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
        if cloud_downlink_bits == 4:
            # Both endpoints keep the same decoded anchor. The next difference
            # includes the previous broadcast's rounding error automatically.
            started = perf_counter()
            if relay is not None:
                broadcast_flat = relay.broadcast(new_flat, cloud_down_bytes)
            else:
                change, _ = roundtrip_int4(
                    new_flat - broadcast_flat, template, cloud_down_bytes, padded=wan4_full_frame
                )
                broadcast_flat = broadcast_flat + change
            int4_wall_s += perf_counter() - started
        elif cloud_downlink_bits == 8:
            broadcast_flat = roundtrip_int8(new_flat, template, cloud_down_bytes, fp32_wire=rounding_only)
        elif cloud_downlink_bits == 16:
            broadcast_flat = new_flat.half().float()
        else:
            broadcast_flat = new_flat
        if diagnostics is not None and (cloud_downlink_bits == 4 or uplink_format == "dense_int4"):
            diagnostics[-1]["int4_wall_s"] = int4_wall_s
        if diagnostics is not None and lan4:
            diagnostics[-1]["lan4_wall_s"] = lan_codec_time
        lan_codec_time = 0.0
        broadcast = _unflatten_like(broadcast_flat, template)
        for eid in edge_ids:
            edge_states[eid] = clone_state(broadcast)

        if average is not None:
            output_model = average.observe(global_model, ctx.accountant.total_time_s)
        if diagnostics is not None:
            diagnostics[-1]["output_average_count"] = average.count if average else 0
            diagnostics[-1]["server_step_scale"] = server_step_scale
        ctx.record_checkpoint(output_model)

    return output_model
