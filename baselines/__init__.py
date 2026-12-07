"""Read-only classical baselines for fair benchmarking."""

from baselines.centralized import run_centralized
from baselines.fedavg import run_fedavg
from baselines.fedprox import run_fedprox
from baselines.local_only import run_local_only_reference
from baselines.scaffold import run_scaffold

BASELINES = {
    "centralized": run_centralized,
    "fedavg": run_fedavg,
    "fedprox": run_fedprox,
    "scaffold": run_scaffold,
}

__all__ = [
    "BASELINES",
    "run_centralized",
    "run_local_only_reference",
    "run_fedavg",
    "run_fedprox",
    "run_scaffold",
]
