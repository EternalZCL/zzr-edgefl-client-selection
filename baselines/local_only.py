"""Local-only lower-bound reference: every client trains strictly in isolation (READ-ONLY)."""

from __future__ import annotations

import time

import numpy as np
import torch

from core.dataset import load_federated_dataset
from core.evaluator import evaluate_model
from core.local_train import LocalTrainer
from core.model import build_model
from core.runner import configure_runtime


def run_local_only_reference(
    cfg: dict,
    seed: int,
    split: str = "val",
    alpha_override: float | None = None,
    steps_per_client: int = 120,
) -> dict:
    """Train each client independently without communication and return mean single-client metrics."""
    configure_runtime(cfg)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = load_federated_dataset(cfg, seed=seed, alpha_override=alpha_override, split=split)
    eval_data = dataset.eval_data
    num_classes = int(cfg["model"]["num_classes"])

    init_model = build_model(num_classes=num_classes, seed=seed)
    init_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    wall_start = time.perf_counter()
    trainer = LocalTrainer(init_model, cfg)
    f1s, accs, worst_classes = [], [], []
    for cid, cdata in sorted(dataset.client_train.items()):
        gen = torch.Generator().manual_seed(seed * 1000 + cid)
        init_model.load_state_dict(trainer.train(init_state, cdata, steps_per_client, gen))
        res = evaluate_model(init_model, eval_data, dataset.client_class_dist, num_classes=num_classes)
        f1s.append(res["macro_f1"])
        accs.append(res["accuracy"])
        worst_classes.append(res["worst20_class_f1"])

    return {
        "method": "local_only",
        "split": split,
        "seed": seed,
        "alpha": float(alpha_override if alpha_override is not None else cfg["dataset"]["dirichlet_alpha"]),
        "macro_f1": round(float(np.mean(f1s)), 6),
        "accuracy": round(float(np.mean(accs)), 6),
        "worst20_client_acc": round(float(np.mean(np.sort(accs)[: max(1, len(accs) // 5)])), 6),
        "worst20_class_f1": round(float(np.mean(worst_classes)), 6),
        "num_params": sum(p.numel() for p in init_model.parameters()),
        "total_local_steps": steps_per_client * len(dataset.client_train),
        "total_time_s": 0.0,
        "time_budget_s": cfg["system"]["time_budget_s"],
        "cloud_syncs": 0,
        "edge_rounds": 0,
        "lan_mb": 0.0,
        "wan_mb": 0.0,
        "total_mb": 0.0,
        "wall_seconds": round(time.perf_counter() - wall_start, 2),
    }
