"""Reusable local SGD / FedProx step helpers for baselines and tracks (READ-ONLY)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def local_sgd_steps(
    model: torch.nn.Module,
    data: tuple[torch.Tensor, torch.Tensor],
    steps: int,
    lr: float,
    batch_size: int,
    rng: torch.Generator,
    prox_mu: float = 0.0,
    anchor_state: dict[str, torch.Tensor] | None = None,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Run `steps` minibatch SGD updates on a client's local dataset and return updated state_dict."""
    model.train()
    x_data, y_data = data
    n = len(y_data)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )

    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=rng)
        xb = x_data[idx]
        yb = y_data[idx]
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb), yb)
        if prox_mu > 0.0 and anchor_state is not None:
            prox = 0.0
            for name, param in model.named_parameters():
                diff = param - anchor_state[name]
                prox = prox + torch.sum(diff * diff)
            loss = loss + 0.5 * prox_mu * prox
        loss.backward()
        optimizer.step()

    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def weighted_average(
    states: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute weighted average of model state_dicts."""
    if not states:
        raise ValueError("states must not be empty")
    if weights is None:
        w = [1.0 / len(states)] * len(states)
    else:
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("Sum of weights must be positive")
        w = [float(x) / total for x in weights]
    out: dict[str, torch.Tensor] = {}
    for k in states[0]:
        acc = torch.zeros_like(states[0][k], dtype=torch.float32)
        for st, wk in zip(states, w):
            acc.add_(st[k].to(torch.float32), alpha=wk)
        out[k] = acc.to(states[0][k].dtype)
    return out
