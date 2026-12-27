"""Single registry for public methods and development ablations."""

from functools import partial

from tracks.combined import (
    ALIGNED_OPTIONS, ALIGNED_POLAR_OPTIONS, SHORT_SYNC_OPTIONS, run_combined,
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

# Controls for the timing, data partition and per-site aggregation studies.
BUFFER = {
    **ALIGNED_POLAR_OPTIONS, "uplink_format": "bitmap", "value_bits": 8,
    "lan_uplink_bits": 4, "cloud_downlink_bits": 4, "compensate_at_uplink": True,
    "smooth_output": True,
}
TWO_SITES = {**BUFFER, "cloud_buffer": 2, "discount_stale": True}
TAIL = {"average_from_fraction": 0.5}
CLOUD16_TAIL = {**TAIL, "cloud_downlink_bits": 16}
LAN16_TAIL = {**CLOUD16_TAIL, "lan_bits": 16}
LAN16_TAIL_K2 = {**LAN16_TAIL, "edge_rounds_per_cloud": 2}

COMBINED_METHODS = {
    **COURSE_GATEWAYS,
    # Change one scheduling or communication choice at a time.
    "edge_links_ema8": LINKS_EMA,
    "edge_rank8_ef": EDGE_RANK,
    "edge_eager_rank8": {**EDGE_RANK, "eager_upload": True},
    "edge_packed": EDGE_PACKED,
    "edge_dual_rank": {**EDGE_PACKED, "uplink_format": "client"},
    "edge_dual4_k2": {**DUAL_PAIR, "factor_bits": 4},
    "edge_distinct": {**DUAL_PAIR, "client_sampling": "tier_distinct"},
    "edge_dual_long": {**DUAL_PAIR, "local_steps": 20, "local_lr_scale": 0.5},
    "edge_dual_idle": {**DUAL_PAIR, "fill_idle": True},
    # Fixed-report controls share the same codecs and output smoothing.
    "edge_buffer4_ema": {**BUFFER, "cloud_buffer": 4},
    "edge_buffer2_ema": TWO_SITES,
    "edge_buffer2_half_ema": {**BUFFER, "cloud_buffer": 2, "cloud_gain": 0.5},
    "edge_async_ema": {**TWO_SITES, "cloud_buffer": 1},
    "edge_async_quarter": {**BUFFER, "cloud_buffer": 1, "cloud_gain": 0.25},
    "edge_prior": {**TWO_SITES, "prior_strength": 1.0},
    "edge_prior_sqrt": {**TWO_SITES, "prior_strength": 0.5},
    # The team's original synchronous baselines and factorial comparisons.
    "combined": {},
    "combined_aligned": {"momentum_mode": "aligned"},
    "combined_fp16_tailavg": CLOUD16_TAIL,
    "combined_lan16_tailavg": LAN16_TAIL,
    "combined_lan16_tailavg_k2": LAN16_TAIL_K2,
    "lan16_polar_tailavg": {**LAN16_TAIL, "matrix_mode": "polar"},
    "lan16_polar_tailavg_k2": {**LAN16_TAIL_K2, "matrix_mode": "polar"},
    "compact_aligned": ALIGNED_OPTIONS,
    "aligned_polar": ALIGNED_POLAR_OPTIONS,
    "aligned_tailavg": {**ALIGNED_OPTIONS, **TAIL},
    "aligned_polar_tailavg": {**ALIGNED_POLAR_OPTIONS, **TAIL},
}

DIRECT_METHODS = {
    **COURSE_DIRECT,
    "direct_rank8_ef": DIRECT_RANK,
    "direct_pipeline": {**DIRECT_RANK, "pipeline": True},
    "direct_pipeline_decay": PIPELINE,
    "direct_pipeline_packed": PACKED_PIPELINE,
    "direct_rotation": ROTATION,
    "direct_rotation_ema16": {**ROTATION, "ema_updates": 16},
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
