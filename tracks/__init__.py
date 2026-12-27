"""Single registry for public methods and development ablations."""

from functools import partial

from tracks.combined import (
    ALIGNED_OPTIONS, ALIGNED_POLAR_OPTIONS, COMPACT_CYCLE_OPTIONS, COMPACT_OPTIONS,
    FLEXIBLE_OPTIONS, FULL_SYNC_OPTIONS, SHORT_SYNC_OPTIONS, run_combined,
)

from tracks.track_a_hierfl import run_track_a_hierfl
from tracks.track_b_compression import run_track_b_compression
from tracks.track_c_antidrift import run_track_c_antidrift

TAIL = {"average_from_fraction": 0.5}
CLOUD16_TAIL = {**TAIL, "cloud_downlink_bits": 16}
LAN16_TAIL = {**CLOUD16_TAIL, "lan_bits": 16}
LAN16_TAIL_K2 = {**LAN16_TAIL, "edge_rounds_per_cloud": 2}
POLAR_UP4 = {**ALIGNED_POLAR_OPTIONS, "uplink_format": "dense_int4"}
POLAR_WAN4 = {**POLAR_UP4, "cloud_downlink_bits": 4}
COMMON_WAN4 = {**POLAR_WAN4, "defer_edge_update": True, "weight_batch_deltas": True}
SPEED_WAN4 = {**COMMON_WAN4, "client_sampling": "speed_batches"}
LAN4_FEEDBACK = {"lan4": "both", "lan_error_feedback": True}

COMBINED_METHODS = {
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
    "polar_raw": {**ALIGNED_POLAR_OPTIONS, "compensate_at_uplink": True},
    "polar_raw_mass": {
        **ALIGNED_POLAR_OPTIONS, "compensate_at_uplink": True, "weight_batch_deltas": True,
    },
    "polar_common_sum": {
        **ALIGNED_POLAR_OPTIONS, "defer_edge_update": True, "weight_batch_deltas": True,
    },
    "polar_common": {**ALIGNED_POLAR_OPTIONS, "defer_edge_update": True},
    "polar_up4": POLAR_UP4,
    "polar_down4": {**ALIGNED_POLAR_OPTIONS, "cloud_downlink_bits": 4},
    "polar_wan4": POLAR_WAN4,
    "polar_up4_frame": {**POLAR_UP4, "wan4_full_frame": True},
    "polar_mask4_frame": {
        **POLAR_UP4, "wan4_full_frame": True, "mask_int4_uplink": True,
    },
    "polar_wan4_frame": {**POLAR_WAN4, "wan4_full_frame": True},
    "polar_raw_wan4": {**POLAR_WAN4, "compensate_at_uplink": True},
    "polar_common_wan4": COMMON_WAN4,
    "polar_common_wan4_frame": {**COMMON_WAN4, "wan4_full_frame": True},
    "polar_speed_wan4": SPEED_WAN4,
    "polar_speed_relay": {**SPEED_WAN4, "lan4": "relay"},
    "polar_speed_relay_frame": {**SPEED_WAN4, "lan4": "relay", "lan4_full_frame": True},
    "polar_speed_lanup4": {**SPEED_WAN4, "lan4": "upload"},
    "polar_speed_lan4": {**SPEED_WAN4, "lan4": "both"},
    "polar_speed_lan4_ef": {**SPEED_WAN4, **LAN4_FEEDBACK},
    "polar_common_lan4_ef": {**COMMON_WAN4, **LAN4_FEEDBACK},
    "polar_speed_lan4_ef_frame": {**SPEED_WAN4, **LAN4_FEEDBACK, "lan4_full_frame": True},
    "polar_speed_lan4_frame": {**SPEED_WAN4, "lan4": "both", "lan4_full_frame": True},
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


TRACKS = {
    "track_a_hierfl": run_track_a_hierfl,
    "track_b_compression": run_track_b_compression,
    "track_c_antidrift": run_track_c_antidrift,
    **{name: partial(run_combined, **options) for name, options in COMBINED_METHODS.items()},
}
