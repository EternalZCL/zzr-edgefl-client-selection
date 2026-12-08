"""Editable AI-Loop strategy tracks (Track A / B / C / Combined)."""

from tracks.combined import run_combined, run_combined_aligned, run_combined_fp16, run_combined_stable
from tracks.temporal_average import (
    run_combined_tailavg, run_combined_fp16_tailavg,
    run_combined_fp16_tailavg_k2, run_combined_lan16_tailavg, run_combined_lan16_tailavg_k2,
)
from tracks.track_a_hierfl import run_track_a_hierfl
from tracks.track_b_compression import run_track_b_compression
from tracks.track_c_antidrift import run_track_c_antidrift

TRACKS = {
    "track_a_hierfl": run_track_a_hierfl,
    "track_b_compression": run_track_b_compression,
    "track_c_antidrift": run_track_c_antidrift,
    "combined": run_combined,
    "combined_aligned": run_combined_aligned,
    "combined_fp16": run_combined_fp16,
    "combined_stable": run_combined_stable,
    "combined_tailavg": run_combined_tailavg,
    "combined_fp16_tailavg": run_combined_fp16_tailavg,
    "combined_fp16_tailavg_k2": run_combined_fp16_tailavg_k2,
    "combined_lan16_tailavg": run_combined_lan16_tailavg,
    "combined_lan16_tailavg_k2": run_combined_lan16_tailavg_k2,
}

__all__ = [
    "TRACKS",
    "run_track_a_hierfl",
    "run_track_b_compression",
    "run_track_c_antidrift",
    "run_combined",
    "run_combined_aligned",
    "run_combined_fp16",
    "run_combined_stable",
]
