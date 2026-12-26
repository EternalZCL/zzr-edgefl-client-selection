"""FedProx uses the same sampling, message format and reduction as FedAvg."""

import torch

from baselines.fedavg import run_fedavg
from core.runner import RunContext


def run_fedprox(ctx: RunContext, mu: float = 0.05) -> torch.nn.Module:
    return run_fedavg(ctx, prox_mu=mu)
