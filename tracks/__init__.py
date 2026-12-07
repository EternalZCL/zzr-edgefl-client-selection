"""Editable AI-Loop strategy tracks (Track A / B / C / Combined)."""

from tracks.combined import run_combined
from tracks.track_a_hierfl import run_track_a_hierfl
from tracks.track_b_compression import run_track_b_compression
from tracks.track_c_antidrift import run_track_c_antidrift

TRACKS = {
    "track_a_hierfl": run_track_a_hierfl,
    "track_b_compression": run_track_b_compression,
    "track_c_antidrift": run_track_c_antidrift,
    "combined": run_combined,
}

__all__ = [
    "TRACKS",
    "run_track_a_hierfl",
    "run_track_b_compression",
    "run_track_c_antidrift",
    "run_combined",
]
