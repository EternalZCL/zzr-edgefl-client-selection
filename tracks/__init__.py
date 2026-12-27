"""Single registry for public methods and development ablations."""

from functools import partial

from tracks.combined import (
    ALIGNED_OPTIONS, ALIGNED_POLAR_OPTIONS, COMPACT_CYCLE_OPTIONS, COMPACT_OPTIONS,
    FLEXIBLE_OPTIONS, FULL_SYNC_OPTIONS, SHORT_SYNC_OPTIONS, run_combined,
)

from tracks.direct import run_direct
from tracks.topology import ROUTES, plan_topology
from tracks.track_a_hierfl import run_track_a_hierfl
from tracks.track_b_compression import run_track_b_compression
from tracks.track_c_antidrift import run_track_c_antidrift

# One four-site update covers twice as many visits as a two-site or direct update.
# The matched comparison uses half-lives of 8 and 16 updates, respectively.
LINKS_EMA = {
    **SHORT_SYNC_OPTIONS, "client_sampling": "tier_aligned", "matrix_mode": "polar",
    "cloud_buffer": 2, "discount_stale": True, "compensate_at_uplink": True,
    "lan_bits": 2, "cloud_downlink_bits": 2, "lan_uplink_bits": 4,
    "uplink_format": "bitmap", "value_bits": 8, "smooth_output": True, "ema_updates": 8,
}
EDGE_RANK = {**LINKS_EMA, "client_rank": 8, "lan_error_feedback": True}
EDGE_PACKED = {**EDGE_RANK, "pack_trits": True}
EDGE_PAIR = {**EDGE_PACKED, "edge_rounds_per_cloud": 2}
DUAL_PAIR = {**EDGE_PAIR, "uplink_format": "client"}

DIRECT_SMOOTH = {"clients_per_edge": 2, "downlink_bits": 2, "ema_updates": 8}
DIRECT_RANK = {**DIRECT_SMOOTH, "client_rank": 8, "error_feedback": True}
PIPELINE = {**DIRECT_RANK, "pipeline": True, "discount_stale": True}
PACKED_PIPELINE = {**PIPELINE, "pack_trits": True}
ROTATION = {**PACKED_PIPELINE, "client_sampling": "tier_static"}

COURSE_GATEWAYS = {
    "edge_dual_ema16": {**DUAL_PAIR, "ema_updates": 16},
    "edge_dual_sync": {**DUAL_PAIR, "cloud_buffer": 4},
    "edge_dual_rank_k2": DUAL_PAIR,
    "edge_packed_k2": EDGE_PAIR,
}
COURSE_DIRECT = {
    "direct_pipeline_ema16": {**PACKED_PIPELINE, "ema_updates": 16},
    "direct_rotation4": {**ROTATION, "factor_bits": 4},
}

# Additional configurations used for mechanism comparisons.
TAIL = {"average_from_fraction": 0.5}
CLOUD16_TAIL = {**TAIL, "cloud_downlink_bits": 16}
LAN16_TAIL = {**CLOUD16_TAIL, "lan_bits": 16}
LAN16_TAIL_K2 = {**LAN16_TAIL, "edge_rounds_per_cloud": 2}
POLAR_BITMAP8 = {**ALIGNED_POLAR_OPTIONS, "uplink_format": "bitmap", "value_bits": 8}
POLAR_LAN_INT4 = {**POLAR_BITMAP8, "lan_uplink_bits": 4}
POLAR_DELTA4 = {**POLAR_LAN_INT4, "cloud_downlink_bits": 4}
PARALLEL_DELTA4 = {**POLAR_DELTA4, **FULL_SYNC_OPTIONS}
UPLINK_SCALE = {**POLAR_DELTA4, "compensate_at_uplink": True}
BUFFERED = {**UPLINK_SCALE, "cloud_buffer": 2, "discount_stale": True}
SMOOTH_BUFFER = {**BUFFERED, "smooth_output": True}
BUFFER_LAN4 = {**SMOOTH_BUFFER, "lan_bits": 4}
BUFFER_LAN2 = {**SMOOTH_BUFFER, "lan_bits": 2, "lan_uplink_bits": 2}
TERNARY_LINKS = {**SMOOTH_BUFFER, "lan_bits": 2, "cloud_downlink_bits": 2}
EDGE_EAGER = {**EDGE_RANK, "eager_upload": True}
# Double the short-visit reference for eight SGD steps at the same nominal displacement.
DUAL_LONG = {**DUAL_PAIR, "local_steps": 20, "local_lr_scale": 0.5}


def scaled_momentum(buffer_size: int) -> dict:
    # Preserve momentum retention and steady-state displacement per four site reports.
    fraction = buffer_size / 4
    momentum = 0.7 ** fraction
    return {
        **UPLINK_SCALE, "cloud_buffer": buffer_size, "smooth_output": True,
        "server_momentum": momentum, "cloud_gain": fraction * (1 - momentum) / (1 - 0.7),
    }


def fixed_visit(steps: int) -> dict:
    # Normalize to ten local steps after decoding, for every visit length in this control.
    return {
        **LINKS_EMA, "local_steps": steps, "local_step_policy": "fixed",
        "compensate_at_uplink": False, "cloud_gain": 10 / steps,
    }


COMBINED_METHODS = {
    **COURSE_GATEWAYS,
    "combined": {},
    "combined_aligned": {"momentum_mode": "aligned"},
    "combined_fp16": {"cloud_downlink_bits": 16},
    "combined_stable": {"momentum_mode": "aligned", "cloud_downlink_bits": 16},
    "combined_tailavg": TAIL,
    "combined_fp16_tailavg": CLOUD16_TAIL,
    "combined_fp16_tailavg_k2": {**CLOUD16_TAIL, "edge_rounds_per_cloud": 2},
    "combined_lan16_tailavg": LAN16_TAIL,
    "combined_lan16_tailavg_k2": LAN16_TAIL_K2,
    "lan16_polar_tailavg": {**LAN16_TAIL, "matrix_mode": "polar"},
    "lan16_polar_tailavg_k2": {**LAN16_TAIL_K2, "matrix_mode": "polar"},
    "aligned_tailavg": {**ALIGNED_OPTIONS, **TAIL},
    "aligned_polar_tailavg": {**ALIGNED_POLAR_OPTIONS, **TAIL},
    "combined_no_momentum": {"server_momentum": 0.0},
    "combined_cycle": {"client_sampling": "cycle"},
    "combined_dense8": {"uplink_format": "dense_int8"},
    "combined_dense8_no_momentum": {"uplink_format": "dense_int8", "server_momentum": 0.0},
    "combined_tail_average": {"average_from_fraction": 0.75},
    "combined_step_decay": {"decay_server_step": True},
    "combined_matched_time": {"local_step_policy": "matched_time"},
    "combined_matched_decay": {"local_step_policy": "matched_time", "decay_server_step": True},
    "combined_short_decay": SHORT_SYNC_OPTIONS,
    "short_cycle": {**SHORT_SYNC_OPTIONS, "client_sampling": "cycle"},
    "short_deferred": {
        **SHORT_SYNC_OPTIONS, "client_sampling": "cycle", "defer_edge_update": True,
    },
    "short_parallel": FULL_SYNC_OPTIONS,
    "short_compact": COMPACT_OPTIONS,
    "short_compact_cycle": COMPACT_CYCLE_OPTIONS,
    "compact_local_pairs": {**COMPACT_OPTIONS, "client_sampling": "tier_local"},
    "compact_aligned": ALIGNED_OPTIONS,
    "aligned_raw_anchor": {**ALIGNED_OPTIONS, "compensate_at_uplink": True},
    "aligned_nesterov": {**ALIGNED_OPTIONS, "nesterov_server": True},
    "aligned_polar": ALIGNED_POLAR_OPTIONS,
    "aligned_polar_bitmap16": {**ALIGNED_POLAR_OPTIONS, "uplink_format": "bitmap", "value_bits": 16},
    "aligned_polar_bitmap8": POLAR_BITMAP8,
    "aligned_polar_bitmap8_lan50": {**POLAR_BITMAP8, "lan_topk_ratio": 0.5},
    "aligned_polar_bitmap8_lan_int4": POLAR_LAN_INT4,
    "aligned_polar_delta4": POLAR_DELTA4,
    "aligned_polar_model4": {**POLAR_DELTA4, "cloud_int4_target": "model"},
    "flexible_delta4": {**POLAR_DELTA4, "client_sampling": "tier_flexible"},
    "deferred_delta4": {**POLAR_DELTA4, "defer_edge_update": True},
    "uplink_scale_delta4": UPLINK_SCALE,
    "edge_buffer4": {**UPLINK_SCALE, "cloud_buffer": 4},
    "edge_buffer2": {**UPLINK_SCALE, "cloud_buffer": 2},
    "edge_async": {**UPLINK_SCALE, "cloud_buffer": 1},
    "edge_buffer2_decay": BUFFERED,
    "edge_buffer4_ema": {**UPLINK_SCALE, "cloud_buffer": 4, "smooth_output": True},
    "edge_buffer2_ema": SMOOTH_BUFFER,
    "edge_lan4": BUFFER_LAN4,
    "edge_lan4_ema8": {**BUFFER_LAN4, "ema_updates": 8},
    "edge_links_ema8": LINKS_EMA,
    "edge_rank4": {**LINKS_EMA, "client_rank": 4},
    "edge_rank8": {**LINKS_EMA, "client_rank": 8},
    "edge_rank4_ef": {**LINKS_EMA, "client_rank": 4, "lan_error_feedback": True},
    "edge_rank8_ef": EDGE_RANK,
    # With the default tiers, halving the reference gives two local steps.
    # Keep the pre-encoding gain at 2.5 and restore the ten-step scale in the cloud.
    "edge_rank8_short": {**EDGE_RANK, "local_steps": 5, "cloud_gain": 2.0},
    "edge_rank8_short_fixed": {**EDGE_RANK, "local_steps": 5},
    "edge_eager": {**LINKS_EMA, "eager_upload": True},
    "edge_eager_rank8": EDGE_EAGER,
    "edge_packed": EDGE_PACKED,
    "edge_packed_sync": {**EDGE_PACKED, "cloud_buffer": 4},
    "edge_packed_k1": {**EDGE_PACKED, "edge_rounds_per_cloud": 1},
    "edge_factor4_k2": {**EDGE_PAIR, "factor_bits": 4},
    "edge_distinct": {**DUAL_PAIR, "client_sampling": "tier_distinct"},
    "edge_dual4_k2": {**DUAL_PAIR, "factor_bits": 4},
    "edge_dual_long": DUAL_LONG,
    "edge_dual_idle": {**DUAL_PAIR, "fill_idle": True},
    "edge_dual4_long": {**DUAL_LONG, "factor_bits": 4},
    "edge_dual_rank": {**EDGE_PACKED, "uplink_format": "client"},
    "edge_eager_packed": {**EDGE_EAGER, "pack_trits": True},
    "edge_cache_half": {**LINKS_EMA, "cache_strength": 0.5},
    "edge_cache_full": {**LINKS_EMA, "cache_strength": 1.0},
    "edge_visit4": fixed_visit(4),
    "edge_visit8": fixed_visit(8),
    "edge_visit10": fixed_visit(10),
    "edge_lan4_model": {**BUFFER_LAN4, "lan_int4_target": "model"},
    "edge_ternary_up": {**BUFFER_LAN4, "lan_uplink_bits": 2},
    "edge_ternary_down": {**SMOOTH_BUFFER, "lan_bits": 2},
    "edge_ternary_links": TERNARY_LINKS,
    "edge_ternary_mixed": {**TERNARY_LINKS, "lan_uplink_bits": (2, 4)},
    "edge_ternary_int3": {**TERNARY_LINKS, "lan_uplink_bits": 3},
    "edge_ternary_lan": BUFFER_LAN2,
    "edge_ternary": {**BUFFER_LAN2, "cloud_downlink_bits": 2},
    "edge_ternary_lan_ef": {**BUFFER_LAN2, "lan_error_feedback": True},
    "edge_ternary_ef": {**BUFFER_LAN2, "cloud_downlink_bits": 2, "lan_error_feedback": True},
    "edge_batch_mass": {**SMOOTH_BUFFER, "weight_batch_deltas": True},
    "edge_prior": {**SMOOTH_BUFFER, "prior_strength": 1.0},
    "edge_prior_sqrt": {**SMOOTH_BUFFER, "prior_strength": 0.5},
    "edge_prior_decay": {**SMOOTH_BUFFER, "prior_strength": 1.0, "decay_prior": True},
    "edge_buffer2_half_ema": {**UPLINK_SCALE, "cloud_buffer": 2, "cloud_gain": 0.5, "smooth_output": True},
    "edge_async_ema": {**SMOOTH_BUFFER, "cloud_buffer": 1},
    "edge_async_scaled": scaled_momentum(1),
    "edge_buffer2_scaled": scaled_momentum(2),
    "edge_async_quarter": {**UPLINK_SCALE, "cloud_buffer": 1, "cloud_gain": 0.25, "smooth_output": True},
    "edge_buffer2_balanced": {**BUFFERED, "balance_sites": True},
    "edge_buffer2_frequency": {**BUFFERED, "correct_frequency": True},
    "edge_sync_then_buffer": {**BUFFERED, "sync_first_half": True},
    "edge_buffer2_half": {**UPLINK_SCALE, "cloud_buffer": 2, "cloud_gain": 0.5},
    "edge_async_decay": {**UPLINK_SCALE, "cloud_buffer": 1, "discount_stale": True},
    "parallel_delta4": PARALLEL_DELTA4,
    "parallel_delta4_long": {**PARALLEL_DELTA4, "local_step_policy": "fixed"},
    "aligned_root": {**ALIGNED_OPTIONS, "matrix_mode": "root"},
    "cycle_polar": {**COMPACT_CYCLE_OPTIONS, "matrix_mode": "polar"},
    "compact_flexible": FLEXIBLE_OPTIONS,
    "aligned_mass": {**ALIGNED_OPTIONS, "weight_batch_deltas": True},
    "cycle_mass": {**COMPACT_CYCLE_OPTIONS, "weight_batch_deltas": True},
    "speed_batches": {**COMPACT_OPTIONS, "client_sampling": "speed_batches"},
    "shuffled_slots": {**COMPACT_OPTIONS, "client_sampling": "shuffled_slots"},
    "short_rounded_cycle": {**COMPACT_CYCLE_OPTIONS, "rounding_only": True},
    "combined_short": {"local_step_policy": "short"},
    "combined_short_unnormalized": {"local_steps": 4, "decay_server_step": True},
}


DIRECT_METHODS = {
    **COURSE_DIRECT,
    "direct_polar4": {"clients_per_edge": 2},
    "direct_ternary_down": {"clients_per_edge": 2, "downlink_bits": 2},
    "direct_ternary_ema8": DIRECT_SMOOTH,
    "direct_rank4": {**DIRECT_SMOOTH, "client_rank": 4},
    "direct_rank8": {**DIRECT_SMOOTH, "client_rank": 8},
    "direct_rank8_ef": DIRECT_RANK,
    "direct_packed": {**DIRECT_RANK, "pack_trits": True},
    "direct_pipeline": {**DIRECT_RANK, "pipeline": True},
    "direct_pipeline_decay": PIPELINE,
    "direct_pipeline_short": {**PIPELINE, "local_steps": 2},
    "direct_pipeline_short_fixed": {**PIPELINE, "local_steps": 2, "cloud_gain": 2.5},
    "direct_pipeline_packed": PACKED_PIPELINE,
    "direct_rotation": ROTATION,
    "direct_rotation_ema16": {**ROTATION, "ema_updates": 16},
    "direct_tiers": {**PACKED_PIPELINE, "client_sampling": "speed_batches"},
    "direct_factor4": {**PIPELINE, "pack_trits": True, "factor_bits": 4},
    "direct_packed_scaled8": {**PIPELINE, "pack_trits": True, "local_steps": 8, "scale_local_lr": True},
    "direct_pipeline_long": {**PIPELINE, "local_steps": 12},
    "direct_pipeline_scaled": {**PIPELINE, "local_steps": 12, "scale_local_lr": True},
    "direct_pipeline_small": {**PIPELINE, "clients_per_edge": 1},
    "direct_polar4_full": {"clients_per_edge": 6},
}


def run_adaptive(ctx, *, policy="adaptive", decision=None, diagnostics=None):
    plan = plan_topology(
        ctx.accountant, ctx.edge_clients, ctx.seed, ctx.initial_model.state_dict(),
        ctx.cfg["system"].get("wan_budget_bytes"), ctx.cfg["system"].get("total_budget_bytes"), policy=policy,
    )
    if decision is not None:
        decision.update(plan)
    return TRACKS[plan["chosen"]](ctx, diagnostics=diagnostics)


TRACKS = {
    **{policy: partial(run_adaptive, policy=policy) for policy in ROUTES},
    **{name: partial(run_direct, **options) for name, options in DIRECT_METHODS.items()},
    "track_a_hierfl": run_track_a_hierfl,
    "track_b_compression": run_track_b_compression,
    "track_c_antidrift": run_track_c_antidrift,
    **{name: partial(run_combined, **options) for name, options in COMBINED_METHODS.items()},
}
