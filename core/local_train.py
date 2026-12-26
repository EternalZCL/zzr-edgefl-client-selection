"""Reusable local SGD / FedProx step helpers for baselines and tracks (READ-ONLY)."""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F

from core.model import clone_state


def _sgd_step(model, optimizer, xb, yb, prox_mu, anchor_state):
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
        _sgd_step(model, optimizer, xb, yb, prox_mu, anchor_state)

    return {k: v.detach().clone() for k, v in model.state_dict().items()}


class LocalTrainer:
    """Reuse one local model per run. Every client starts from its received state."""

    def __init__(self, initial_model: torch.nn.Module, cfg: dict, prox_mu: float = 0.0):
        self.lr = float(cfg["training"]["lr"])
        self.batch_size = int(cfg["training"]["batch_size"])
        self.prox_mu = prox_mu
        self.model = deepcopy(initial_model).train()
        self.graph = None
        if cfg.get("device", "cpu") == "cuda":
            self._capture_cuda_step()

    def _capture_cuda_step(self) -> None:
        # The fixed CNN has no running buffers. Momentum-free SGD has no state
        # across steps, so a single captured step can serve every client.
        self.model.cuda()
        self.anchor = clone_state(self.model.state_dict())
        self.xb = torch.zeros(self.batch_size, 1, 28, 28, device="cuda")
        self.yb = torch.zeros(self.batch_size, dtype=torch.long, device="cuda")
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        args = self.model, optimizer, self.xb, self.yb, self.prox_mu, self.anchor
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _sgd_step(*args)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            _sgd_step(*args)

    def train(
        self,
        anchor: dict[str, torch.Tensor],
        data: tuple[torch.Tensor, torch.Tensor],
        steps: int,
        rng: torch.Generator,
    ) -> dict[str, torch.Tensor]:
        if self.graph is None:
            self.model.load_state_dict(anchor)
            return local_sgd_steps(
                self.model, data, steps=steps, lr=self.lr, batch_size=self.batch_size,
                rng=rng, prox_mu=self.prox_mu, anchor_state=anchor,
            )

        # Capture and warm-up operate on scratch weights. Reset weights and
        # proximal anchor before every visit and keep the CPU sampling stream.
        for name, value in self.anchor.items():
            value.copy_(anchor[name], non_blocking=True)
        self.model.load_state_dict(self.anchor)
        x, y = data
        indices = torch.randint(len(y), (steps, self.batch_size), generator=rng)
        batches = x[indices].cuda(non_blocking=True)
        labels = y[indices].cuda(non_blocking=True)
        for xb, yb in zip(batches, labels):
            self.xb.copy_(xb)
            self.yb.copy_(yb)
            self.graph.replay()

        state = self.model.state_dict()
        flat = torch.nn.utils.parameters_to_vector(state.values()).cpu()
        parts = flat.split([v.numel() for v in state.values()])
        return {name: part.view_as(state[name]) for name, part in zip(state, parts)}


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
