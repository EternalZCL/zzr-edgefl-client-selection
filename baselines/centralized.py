"""Centralized upper-bound reference (all training data pooled on cloud; READ-ONLY)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from core.model import build_model
from core.runner import RunContext


def run_centralized(ctx: RunContext) -> torch.nn.Module:
    """Train SmallCNN centrally on pooled client training data (privacy-violating upper bound)."""
    tr_cfg = ctx.cfg["training"]
    batch_size = int(tr_cfg["batch_size"])
    lr = float(tr_cfg["lr"])

    xs = torch.cat([xy[0] for xy in ctx.client_train.values()], dim=0)
    ys = torch.cat([xy[1] for xy in ctx.client_train.values()], dim=0)
    n = len(ys)

    device = ctx.cfg.get("device", "cpu")
    xs, ys = xs.to(device), ys.to(device)
    model = build_model(num_classes=int(ctx.cfg["model"]["num_classes"]), seed=ctx.seed)
    model.load_state_dict(ctx.initial_model.state_dict())
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    rng = torch.Generator().manual_seed(ctx.seed + 101)

    ctx.accountant.charge_dataset_upload(xs, ys)
    epochs = 10
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=rng).to(device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xs[idx]), ys[idx])
            loss.backward()
            optimizer.step()

    ctx.accountant.total_local_steps += epochs * ((n + batch_size - 1) // batch_size)
    return model.cpu()
