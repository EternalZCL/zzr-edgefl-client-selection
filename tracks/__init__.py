"""Editable AI-Loop strategy tracks (Track A / B / C / Combined)."""

from functools import partial

from tracks.combined import (
    ALIGNED_OPTIONS, ALIGNED_POLAR_OPTIONS, COMPACT_CYCLE_OPTIONS, COMPACT_OPTIONS,
    FLEXIBLE_OPTIONS, SHORT_SYNC_OPTIONS, run_combined,
)
from tracks.track_a_hierfl import run_track_a_hierfl
from tracks.track_b_compression import run_track_b_compression
from tracks.track_c_antidrift import run_track_c_antidrift

TRACKS = {
    "track_a_hierfl": run_track_a_hierfl,
    "track_b_compression": run_track_b_compression,
    "track_c_antidrift": run_track_c_antidrift,
    "combined": run_combined,
    "combined_short_decay": partial(run_combined, **SHORT_SYNC_OPTIONS),
    "short_compact": partial(run_combined, **COMPACT_OPTIONS),
    "short_compact_cycle": partial(run_combined, **COMPACT_CYCLE_OPTIONS),
    "compact_aligned": partial(run_combined, **ALIGNED_OPTIONS),
    "aligned_polar": partial(run_combined, **ALIGNED_POLAR_OPTIONS),
    "compact_flexible": partial(run_combined, **FLEXIBLE_OPTIONS),
}

__all__ = [
    "TRACKS",
    "run_track_a_hierfl",
    "run_track_b_compression",
    "run_track_c_antidrift",
    "run_combined",
]
