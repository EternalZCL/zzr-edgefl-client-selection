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
from tracks.edge_events import training_events
from tracks.scheduling import client_batches
from tracks.server_direction import matrix_direction, positive_alignment
from tracks.temporal_average import TailAverage
from tracks.track_b_compression import _flatten_state, _topk_compress, _unflatten_like
from tracks.quantization import (
    LowRankUpload, bitmap_bytes, block_bytes, broadcast_blocks, downlink_state, pack_bitmap_topk, roundtrip_blocks,
    roundtrip_int8, unpack_bitmap_topk, upload_segments,
)

SHORT_SYNC_OPTIONS = {"local_step_policy": "short", "decay_server_step": True}
FULL_SYNC_OPTIONS = {**SHORT_SYNC_OPTIONS, "clients_per_edge": 6, "edge_rounds_per_cloud": 1}
COMPACT_OPTIONS = {**SHORT_SYNC_OPTIONS, "lan_bits": 8, "cloud_downlink_bits": 8}
COMPACT_CYCLE_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "cycle"}
ALIGNED_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "tier_aligned"}
ALIGNED_POLAR_OPTIONS = {**ALIGNED_OPTIONS, "matrix_mode": "polar"}
FLEXIBLE_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "tier_flexible"}


def train_with_local_prior(trainer, anchor, data, steps, rng, strength):
    """Shift the final bias for local cross-entropy, then return to shared coordinates."""
    bias = "classifier.3.bias"
    counts = torch.bincount(data[1], minlength=anchor[bias].numel())
    log_counts = torch.log1p(counts.float())
    shift = strength * (log_counts - log_counts.mean())
    # Shift the proximal anchor too, so differences from the received model are unchanged.
    shifted = {**anchor, bias: anchor[bias] + shift}
    result = trainer.train(shifted, data, steps, rng)
    result[bias] = result[bias] - shift
    return result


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
    lan_topk_ratio: float | None = None,
    lan_uplink_bits: int | tuple[int, int] | None = None,
    client_rank: int | None = None,
    lan_error_feedback: bool = False,
    lan_int4_target: str = "delta",
    cloud_int4_target: str = "delta",
    cloud_buffer: int | None = None,
    discount_stale: bool = False,
    cloud_gain: float = 1.0,
    sync_first_half: bool = False,
    balance_sites: bool = False,
    eager_upload: bool = False,
    correct_frequency: bool = False,
    cache_strength: float = 0.0,
    smooth_output: bool = False,
    ema_updates: float | None = None,
    prior_strength: float = 0.0,
    decay_prior: bool = False,
) -> torch.nn.Module:
    if lan_bits not in (2, 4, 8, 16, 32) or cloud_downlink_bits not in (2, 4, 8, 16, 32):
        raise ValueError("Downlinks support ternary, INT4, INT8, FP16 or FP32")
    if lan_int4_target not in ("delta", "model") or cloud_int4_target not in ("delta", "model"):
        raise ValueError("Block downlinks must encode a delta or a model")
    if lan_topk_ratio is not None and (lan_bits != 8 or rounding_only or not 0 < lan_topk_ratio <= 1):
        raise ValueError("Sparse LAN deltas require an INT8 link and a ratio in (0, 1]")
    if lan_uplink_bits is not None and (
        lan_bits > 8 or rounding_only or lan_topk_ratio is not None
    ):
        raise ValueError("Block uploads require a quantized LAN downlink and no LAN sparsification")
    if momentum_mode not in ("heavy_ball", "aligned"):
        raise ValueError("momentum_mode must be heavy_ball or aligned")
    if compensate_at_uplink and (local_step_policy != "short" or lan_bits > 8 or defer_edge_update):
        raise ValueError("Uplink compensation requires equal short steps and sequential compact updates")
    if weight_batch_deltas and defer_edge_update:
        raise ValueError("Batch deltas require sequential edge updates")
    if defer_edge_update and client_sampling in ("speed_batches", "shuffled_slots"):
        raise ValueError("An edge may be idle in the final batch of a speed sweep")
    if rounding_only and (lan_bits != 8 or cloud_downlink_bits != 8):
        raise ValueError("rounding_only applies to the compact dense-link codec")
    if uplink_format not in ("topk", "bitmap", "dense_int8"):
        raise ValueError("uplink_format must be 'topk', 'bitmap' or 'dense_int8'")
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
    if lan_bits in (2, 4):
        lan_down_bytes = block_bytes(total_params, lan_bits)
    else:
        lan_down_bytes = dense_bytes(template, 32 if rounding_only else lan_bits)
    lan_up_bytes = lan_down_bytes
    if client_rank:
        client_codec = LowRankUpload(template, client_rank)
        lan_up_bytes = client_codec.size
    elif lan_topk_ratio is not None:
        lan_k = max(1, round(total_params * lan_topk_ratio))
        lan_up_bytes = bitmap_bytes(total_params, lan_k, 8)
    elif isinstance(lan_uplink_bits, tuple):
        segments = upload_segments(template, lan_uplink_bits)
        lan_up_bytes = sum(size for _, _, size in segments)
    elif lan_uplink_bits is not None:
        lan_up_bytes = block_bytes(total_params, lan_uplink_bits)
    upload_bits = lan_uplink_bits if lan_uplink_bits is not None else lan_bits
    if cloud_downlink_bits in (2, 4):
        cloud_down_bytes = block_bytes(total_params, cloud_downlink_bits)
    else:
        cloud_down_bytes = dense_bytes(template, 32 if rounding_only else cloud_downlink_bits)
    k_nonzero = max(1, min(total_params, int(round(total_params * topk_ratio))))
    if uplink_format == "dense_int8":
        wan_up_bytes = dense_bytes(template, bits=8)
    elif uplink_format == "bitmap":
        wan_up_bytes = bitmap_bytes(total_params, k_nonzero, value_bits)
    else:
        wan_up_bytes = sparse_bytes(k_nonzero, total_params, value_bits=value_bits)

    edge_states = {eid: clone_state(template) for eid in edge_ids}
    initial_flat = _flatten_state(template)
    broadcasts = dict.fromkeys(edge_ids, initial_flat)
    if lan_bits in (2, 4):
        client_broadcasts = dict.fromkeys(client_ids, initial_flat)
    if lan_error_feedback:
        client_residuals = dict.fromkeys(client_ids, torch.zeros_like(initial_flat))
    versions = dict.fromkeys(edge_ids, 0)
    edge_residuals = {eid: torch.zeros(total_params, dtype=torch.float32) for eid in edge_ids}
    server_velocity = torch.zeros(total_params, dtype=torch.float32)
    output_model = global_model
    average = None
    if smooth_output or ema_updates:
        average = TailAverage(global_model, 0.0)
    elif average_from_fraction is not None:
        average = TailAverage(global_model, average_from_fraction * ctx.accountant.time_budget_s)
    ctx.record_checkpoint(global_model)

    edge_weights = dict.fromkeys(edge_ids, 0.0)
    participants = {eid: set() for eid in edge_ids}
    pending = {eid: [] for eid in edge_ids}
    if weight_batch_deltas:
        weighted_deltas = {eid: torch.zeros_like(initial_flat) for eid in edge_ids}
    report_budget = ctx.cfg["system"].get("report_budget") if cloud_buffer is not None else None
    reports = 0
    visits = dict.fromkeys(edge_ids, 0)
    last_reports: dict[int, tuple[torch.Tensor, float]] = {}
    inbox: dict[int, tuple[torch.Tensor, float]] = {}
    events = training_events(
        ctx.accountant, schedule, edge_ids, client_steps, edge_rounds_per_cloud,
        lan_down_bytes, lan_up_bytes + SAMPLE_COUNT_BYTES,
        cloud_down_bytes, wan_up_bytes + SAMPLE_COUNT_BYTES, cloud_buffer,
        sync_first_half=sync_first_half, report_budget=report_budget, balance_sites=balance_sites,
        eager_upload=eager_upload,
    )
    for batch, selected_by_edge, responding in events:
        if batch is not None:
            for eid, chosen in selected_by_edge.items():
                participants[eid].update(chosen)
                edge_model = edge_states[eid]
                if lan_bits in (2, 4):
                    edge_flat = _flatten_state(edge_model)
                    broadcast_blocks(
                        edge_flat, chosen, client_broadcasts, lan_bits, lan_down_bytes, lan_int4_target
                    )
                elif lan_bits == 8:
                    edge_flat = _flatten_state(edge_model)
                    received = roundtrip_int8(edge_flat, template, lan_down_bytes, fp32_wire=rounding_only)
                    anchor = _unflatten_like(received, template)
                else:
                    anchor = downlink_state(edge_model, lan_bits)
                for cid in chosen:
                    if lan_bits in (2, 4):
                        received = client_broadcasts[cid]
                        anchor = _unflatten_like(received, template)
                    local = (anchor, ctx.client_train[cid], client_steps[cid], client_rngs[cid])
                    if prior_strength:
                        strength = prior_strength
                        if decay_prior:
                            previous_visits = ctx.accountant.client_participations[cid] - 1
                            size = len(ctx.client_train[cid][1])
                            seen = previous_visits * client_steps[cid] * min(size, trainer.batch_size)
                            strength /= 1 + seen / size
                        st = train_with_local_prior(trainer, *local, strength)
                    else:
                        st = trainer.train(*local)
                    if lan_bits <= 8:
                        # The client sees only the decoded LAN model. The edge
                        # adds the paid, decoded delta to its own unrounded state.
                        delta = _flatten_state(st) - received
                        if lan_error_feedback:
                            delta = delta + client_residuals[cid]
                        if client_rank:
                            decoded = client_codec.roundtrip(delta)
                        elif lan_topk_ratio is not None:
                            decoded = unpack_bitmap_topk(pack_bitmap_topk(delta, lan_k, 8))
                        elif isinstance(upload_bits, tuple):
                            decoded = torch.cat([
                                roundtrip_blocks(delta[span], bits, size) for span, bits, size in segments
                            ])
                        elif upload_bits in (2, 3, 4):
                            decoded = roundtrip_blocks(delta, upload_bits, lan_up_bytes)
                        else:
                            decoded = roundtrip_int8(delta, template, lan_up_bytes, fp32_wire=rounding_only)
                        if lan_error_feedback:
                            client_residuals[cid] = delta - decoded
                        scale = 1.0 if compensate_at_uplink else local_steps / client_steps[cid]
                        st = _unflatten_like(edge_flat + scale * decoded, template)
                    else:
                        st = downlink_state(st, lan_bits)
                        if client_steps[cid] != local_steps:
                            scale = local_steps / client_steps[cid]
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
            continue

        for eid in (selected_by_edge if eager_upload else responding):
            # The edge can subtract only the model it actually received.
            if weight_batch_deltas:
                # Preserve the scale of a sum of sequential batch updates.
                delta = weighted_deltas[eid] * (edge_rounds_per_cloud / edge_weights[eid])
            else:
                delta = _flatten_state(edge_states[eid]) - broadcasts[eid]
            if compensate_at_uplink:
                # Scale the current sweep once, leaving the previous residual untouched.
                delta.mul_(local_steps / shortest)
            delta = delta + edge_residuals[eid]
            if uplink_format == "dense_int8":
                sent = roundtrip_int8(delta, template, wan_up_bytes)
            elif uplink_format == "bitmap":
                payload = pack_bitmap_topk(delta, k_nonzero, value_bits)
                sent = unpack_bitmap_topk(payload)
            else:
                sent, _ = _topk_compress(delta, topk_ratio, value_bits=value_bits)
            edge_residuals[eid] = delta - sent
            w = max(1.0, edge_weights[eid])
            inbox[eid] = (sent, w)
        if not responding:
            continue

        old_global_state = clone_state(global_model.state_dict())
        old_flat = _flatten_state(old_global_state)
        agg_delta = torch.zeros(total_params, dtype=torch.float32)
        total_w = 0.0
        reports += len(responding)
        if correct_frequency:
            for eid in responding:
                visits[eid] += 1

        # Freeze the reference before incorporating any update from this group.
        cached_mean = None
        if cache_strength and len(last_reports) == len(edge_ids):
            cached_mass = sum(weight for _, weight in last_reports.values())
            cached_mean = torch.zeros_like(agg_delta)
            for previous, weight in last_reports.values():
                cached_mean.add_(previous, alpha=weight / cached_mass)

        for eid in responding:
            sent, w = inbox.pop(eid)
            # Keep the original denominator so a lone stale update is attenuated too.
            gain = cloud_gain
            if discount_stale and cloud_buffer is not None:
                lag = ctx.accountant.cloud_syncs - 1 - versions[eid]
                gain /= 1 + lag
            if correct_frequency and all(visits.values()):
                gain *= reports / (len(edge_ids) * visits[eid])
            agg_delta.add_(sent, alpha=w * gain)
            if cache_strength:
                if cached_mean is not None:
                    offset = cached_mean - last_reports[eid][0]
                    agg_delta.add_(offset, alpha=w * gain * cache_strength)
                last_reports[eid] = (sent, w)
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
                "unique_clients": sum(len(participants[e]) for e in responding),
                "local_steps_so_far": ctx.accountant.total_local_steps,
                "lan_bytes_so_far": ctx.accountant.lan_bytes,
                "wan_bytes_so_far": ctx.accountant.wan_bytes,
                "delta_norm": delta_norm,
                "velocity_norm": velocity_norm,
                "delta_velocity_cosine": cosine,
            })
            if cloud_buffer is not None:
                diagnostics[-1]["responding_edges"] = responding
                diagnostics[-1]["version_lags"] = [
                    ctx.accountant.cloud_syncs - 1 - versions[e] for e in responding
                ]
        momentum = server_momentum
        if momentum_mode == "aligned":
            momentum *= positive_alignment(server_velocity, avg_delta)
        server_velocity.mul_(momentum).add_(avg_delta)
        server_step_scale = 1.0
        if decay_server_step:
            if report_budget is None or ctx.cfg["training"].get("keep_clock_decay"):
                remaining = ctx.accountant.remaining_time_s / ctx.accountant.time_budget_s
            else:
                # Evaluate decay at the midpoint of this group of reports.
                remaining = (report_budget - reports + len(responding) / 2) / report_budget
            server_step_scale = min(1.0, 2.0 * remaining)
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
        if cloud_downlink_bits in (2, 4):
            broadcast_blocks(
                new_flat, responding, broadcasts, cloud_downlink_bits, cloud_down_bytes, cloud_int4_target
            )
        else:
            if cloud_downlink_bits == 8:
                received = roundtrip_int8(new_flat, template, cloud_down_bytes, fp32_wire=rounding_only)
            elif cloud_downlink_bits == 16:
                received = new_flat.half().float()
            else:
                received = new_flat
            for eid in responding:
                broadcasts[eid] = received
        for eid in responding:
            if cloud_buffer is not None:
                versions[eid] = ctx.accountant.cloud_syncs
            edge_states[eid] = clone_state(_unflatten_like(broadcasts[eid], template))
            participants[eid].clear()
            edge_weights[eid] = 0.0
            if weight_batch_deltas:
                weighted_deltas[eid].zero_()

        if average is not None:
            weight = None
            if ema_updates:
                weight = average.normalized_weight(ema_updates)
            elif smooth_output:
                weight = 1 - 0.5 ** (len(responding) / len(edge_ids))
            output_model = average.observe(global_model, ctx.accountant.total_time_s, weight=weight)
        if diagnostics is not None:
            diagnostics[-1]["output_average_count"] = average.count if average else 0
            diagnostics[-1]["server_step_scale"] = server_step_scale
        ctx.record_checkpoint(output_model)

    return output_model
