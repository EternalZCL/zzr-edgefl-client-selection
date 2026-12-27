"""Site training, compressed reports and buffered cloud aggregation."""

from __future__ import annotations

from time import perf_counter

import torch

from core.local_train import LocalTrainer, weighted_average
from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, dense_bytes, sparse_bytes
from core.runner import RunContext
from tracks.edge_events import training_events
from tracks.scheduling import client_batches, local_step_counts, remaining_fraction
from tracks.server_direction import matrix_direction, positive_alignment
from tracks.temporal_average import TailAverage
from tracks.track_b_compression import _flatten_state, _topk_compress, _unflatten_like
from tracks.quantization import (
    ClientUpload, bitmap_bytes, block_bytes, broadcast_blocks, downlink_format, downlink_state, pack_bitmap_topk,
    roundtrip_int8, unpack_bitmap_topk,
)

SHORT_SYNC_OPTIONS = {"local_step_policy": "short", "decay_server_step": True}
COMPACT_OPTIONS = {**SHORT_SYNC_OPTIONS, "lan_bits": 8, "cloud_downlink_bits": 8}
ALIGNED_OPTIONS = {**COMPACT_OPTIONS, "client_sampling": "tier_aligned"}
ALIGNED_POLAR_OPTIONS = {**ALIGNED_OPTIONS, "matrix_mode": "polar"}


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
    local_lr_scale: float = 1.0,
    fill_idle: bool = False,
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
    lan_bits: int = 32,
    cloud_downlink_bits: int = 32,
    pack_trits: bool = False,
    momentum_mode: str = "heavy_ball",
    compensate_at_uplink: bool = False,
    matrix_mode: str | None = None,
    lan_uplink_bits: int | None = None,
    client_rank: int | None = None,
    factor_bits: int = 8,
    lan_error_feedback: bool = False,
    cloud_buffer: int | None = None,
    discount_stale: bool = False,
    cloud_gain: float = 1.0,
    balance_sites: bool = False,
    eager_upload: bool = False,
    smooth_output: bool = False,
    ema_updates: float | None = None,
    prior_strength: float = 0.0,
) -> torch.nn.Module:
    if lan_bits not in (2, 4, 8, 16, 32) or cloud_downlink_bits not in (2, 4, 8, 16, 32):
        raise ValueError("Downlinks support ternary, INT4, INT8, FP16 or FP32")
    if momentum_mode not in ("heavy_ball", "aligned"):
        raise ValueError("momentum_mode must be heavy_ball or aligned")
    if compensate_at_uplink and (local_step_policy != "short" or lan_bits > 8):
        raise ValueError("Uplink compensation requires equal short steps and sequential compact updates")
    if uplink_format not in ("topk", "bitmap", "client"):
        raise ValueError("uplink_format must be 'topk', 'bitmap' or 'client'")
    if uplink_format == "client" and lan_bits > 8:
        raise ValueError("Matching uplinks require a quantized client encoder")
    if average_from_fraction is not None and not 0 <= average_from_fraction < 1:
        raise ValueError("average_from_fraction must be in [0, 1)")
    if local_step_policy not in ("fixed", "matched_time", "short"):
        raise ValueError("local_step_policy must be 'fixed', 'matched_time' or 'short'")
    num_classes = int(ctx.cfg["model"]["num_classes"])

    global_model = build_model(num_classes=num_classes)
    global_model.load_state_dict(clone_state(ctx.initial_model.state_dict()))
    training = ctx.cfg["training"]
    local_cfg = {**ctx.cfg, "training": {**training, "lr": training["lr"] * local_lr_scale}}
    standard = LocalTrainer(ctx.initial_model, local_cfg, prox_mu)
    if fill_idle:
        if not compensate_at_uplink or cloud_buffer is None:
            raise ValueError("Idle work requires buffered short visits with uplink compensation")
        half_lr = {**local_cfg["training"], "lr": standard.lr / 2}
        extended = LocalTrainer(ctx.initial_model, {**local_cfg, "training": half_lr}, prox_mu)

    edge_ids = sorted(ctx.edge_clients.keys())
    client_ids = sorted(ctx.client_train.keys())
    schedule = client_batches(
        ctx.edge_clients, ctx.accountant.client_multipliers, seed=ctx.seed,
        sampling=client_sampling, clients_per_edge=clients_per_edge,
        edge_rounds_per_cloud=edge_rounds_per_cloud,
    )
    client_rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in client_ids}
    client_steps = local_step_counts(ctx.accountant, local_steps, local_step_policy)
    shortest = min(client_steps.values())

    template = global_model.state_dict()
    total_params = sum(int(v.numel()) for v in template.values())
    if lan_bits in (2, 4):
        lan_format = downlink_format(lan_bits, pack_trits)
        lan_down_bytes = block_bytes(total_params, lan_format)
    else:
        lan_down_bytes = dense_bytes(template, lan_bits)
    lan_up_bytes = lan_down_bytes
    if lan_bits <= 8:
        upload_bits = lan_uplink_bits if lan_uplink_bits is not None else lan_bits
        client_upload = ClientUpload(
            template, upload_bits, rank=client_rank, factor_bits=factor_bits,
            error_feedback=lan_error_feedback,
        )
        lan_up_bytes = client_upload.size
    if cloud_downlink_bits in (2, 4):
        cloud_format = downlink_format(cloud_downlink_bits, pack_trits)
        cloud_down_bytes = block_bytes(total_params, cloud_format)
    else:
        cloud_down_bytes = dense_bytes(template, cloud_downlink_bits)
    k_nonzero = max(1, min(total_params, int(round(total_params * topk_ratio))))
    if uplink_format == "client":
        wan_up_bytes = client_upload.size
    elif uplink_format == "bitmap":
        wan_up_bytes = bitmap_bytes(total_params, k_nonzero, value_bits)
    else:
        wan_up_bytes = sparse_bytes(k_nonzero, total_params, value_bits=value_bits)

    edge_states = {eid: clone_state(template) for eid in edge_ids}
    # New cloud versions are assigned out of place so old recipients keep their own starting point.
    global_flat = _flatten_state(template)
    broadcasts = dict.fromkeys(edge_ids, global_flat)
    if lan_bits in (2, 4):
        client_broadcasts = dict.fromkeys(client_ids, global_flat)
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
    limits = ctx.cfg["system"] if cloud_buffer is not None else {}
    report_budget = limits.get("report_budget")
    if "visit_budget" in limits:
        report_budget = limits["visit_budget"] // (clients_per_edge * edge_rounds_per_cloud)
    wan_budget = limits.get("wan_budget_bytes")
    total_budget = limits.get("total_budget_bytes")
    reports = 0
    inbox: dict[int, tuple[torch.Tensor, float]] = {}
    events = training_events(
        ctx.accountant, schedule, edge_ids, client_steps, edge_rounds_per_cloud,
        lan_down_bytes, lan_up_bytes + SAMPLE_COUNT_BYTES,
        cloud_down_bytes, wan_up_bytes + SAMPLE_COUNT_BYTES, cloud_buffer,
        report_budget=report_budget, balance_sites=balance_sites,
        eager_upload=eager_upload, wan_budget_bytes=wan_budget, total_budget_bytes=total_budget,
        clients_per_edge=clients_per_edge, fill_idle=fill_idle,
    )
    for batch, selected_by_edge, responding in events:
        if batch is not None:
            for eid, chosen in selected_by_edge.items():
                participants[eid].update(chosen)
                edge_model = edge_states[eid]
                if lan_bits in (2, 4):
                    edge_flat = _flatten_state(edge_model)
                    broadcast_blocks(
                        edge_flat, list(chosen), client_broadcasts, lan_format, lan_down_bytes, "delta"
                    )
                elif lan_bits == 8:
                    edge_flat = _flatten_state(edge_model)
                    received = roundtrip_int8(edge_flat, template, lan_down_bytes)
                    anchor = _unflatten_like(received, template)
                else:
                    anchor = downlink_state(edge_model, lan_bits)
                updates, weights = [], []
                for cid, count in chosen.items():
                    trainer = extended if fill_idle and count > client_steps[cid] else standard
                    if lan_bits in (2, 4):
                        received = client_broadcasts[cid]
                        anchor = _unflatten_like(received, template)
                    local = (anchor, ctx.client_train[cid], count, client_rngs[cid])
                    if prior_strength:
                        st = train_with_local_prior(trainer, *local, prior_strength)
                    else:
                        st = trainer.train(*local)
                    if lan_bits <= 8:
                        # The client sees only the decoded LAN model. The edge
                        # adds the paid, decoded delta to its own unrounded state.
                        delta = _flatten_state(st) - received
                        decoded = client_upload.transmit(cid, delta)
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
                    updates.append(st)
                    weights.append(float(len(ctx.client_train[cid][1])))
                edge_states[eid] = weighted_average(updates, weights)
                edge_weights[eid] += sum(weights)
            continue

        for eid in (selected_by_edge if eager_upload else responding):
            # The edge can subtract only the model it actually received.
            delta = _flatten_state(edge_states[eid]) - broadcasts[eid]
            if compensate_at_uplink:
                # Scale the current sweep once, leaving the previous residual untouched.
                delta.mul_(local_steps / shortest)
            delta = delta + edge_residuals[eid]
            if uplink_format == "client":
                # Share the wire format only. The gateway owns a separate residual.
                sent = client_upload.encode_decode(delta)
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

        agg_delta = torch.zeros(total_params, dtype=torch.float32)
        total_w = 0.0
        reports += len(responding)

        for eid in responding:
            sent, w = inbox.pop(eid)
            # Keep the original denominator so a lone stale update is attenuated too.
            gain = cloud_gain
            if discount_stale and cloud_buffer is not None:
                lag = ctx.accountant.cloud_syncs - 1 - versions[eid]
                gain /= 1 + lag
            agg_delta.add_(sent, alpha=w * gain)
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
                remaining = remaining_fraction(ctx.accountant, wan_budget, total_budget)
            else:
                # Evaluate decay at the midpoint of this group of reports.
                remaining = (report_budget - reports + len(responding) / 2) / report_budget
            server_step_scale = min(1.0, 2.0 * remaining)
        direction = server_velocity
        if matrix_mode is not None:
            started = perf_counter()
            direction = matrix_direction(
                direction, template, matrix_mode, diagnostics[-1] if diagnostics is not None else None
            )
            if diagnostics is not None:
                diagnostics[-1]["matrix_wall_s"] = perf_counter() - started
        global_flat = global_flat + server_step_scale * direction
        global_model.load_state_dict(_unflatten_like(global_flat, template))
        if cloud_downlink_bits in (2, 4):
            broadcast_blocks(
                global_flat, responding, broadcasts, cloud_format, cloud_down_bytes, "delta"
            )
        else:
            if cloud_downlink_bits == 8:
                received = roundtrip_int8(global_flat, template, cloud_down_bytes)
            elif cloud_downlink_bits == 16:
                received = global_flat.half().float()
            else:
                received = global_flat
            for eid in responding:
                broadcasts[eid] = received
        for eid in responding:
            if cloud_buffer is not None:
                versions[eid] = ctx.accountant.cloud_syncs
            edge_states[eid] = clone_state(_unflatten_like(broadcasts[eid], template))
            participants[eid].clear()
            edge_weights[eid] = 0.0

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
