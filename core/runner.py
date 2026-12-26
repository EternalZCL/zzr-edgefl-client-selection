"""Unified experiment runner with strict val/test isolation and trace logging (READ-ONLY)."""

from __future__ import annotations

from copy import deepcopy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import yaml

from core.dataset import FederatedDataset, load_federated_dataset
from core.evaluator import evaluate_model
from core.model import SmallCNN, build_model, count_parameters
from core.network import BudgetAccountant, build_accountant


@dataclass
class RunContext:
    """Strictly sanitized context passed to methods: NEVER exposes val or test data."""

    cfg: dict
    seed: int
    client_train: dict[int, tuple[torch.Tensor, torch.Tensor]]
    edge_clients: dict[int, list[int]]
    accountant: BudgetAccountant
    initial_model: SmallCNN
    _checkpoint_hook: Callable[[torch.nn.Module], None]

    def record_checkpoint(self, model: torch.nn.Module) -> None:
        """Notify runner to log progress curve (returns None so val metrics never leak)."""
        self._checkpoint_hook(model)


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def configure_cpu(num_threads: int = 4) -> None:
    """Keep CPU thread usage predictable across machines and avoid oversubscription."""
    torch.set_num_threads(max(1, min(num_threads, torch.get_num_threads())))


def configure_runtime(cfg: dict) -> None:
    configure_cpu(4)
    torch.use_deterministic_algorithms(cfg.get("deterministic", False))
    if cfg.get("device", "cpu") == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requires a GPU-enabled PyTorch environment")
        if cfg["dataset"]["min_samples_per_client"] < cfg["training"]["batch_size"]:
            raise ValueError("CUDA graph replay requires a full batch at every client")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True


def run_experiment(
    method_name: str,
    method_fn: Callable[[RunContext], torch.nn.Module],
    cfg: dict,
    seed: int,
    split: str = "val",
    alpha_override: float | None = None,
    budget_override: float | None = None,
    log_path: str | Path | None = "results/experiments.jsonl",
) -> dict:
    """Execute one seeded run under immutable judge rules and optionally append JSONL summary."""
    run_cfg = deepcopy(cfg)
    if alpha_override is not None:
        run_cfg["dataset"]["dirichlet_alpha"] = float(alpha_override)
    if budget_override is not None:
        run_cfg["system"]["time_budget_s"] = float(budget_override)

    configure_runtime(run_cfg)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset: FederatedDataset = load_federated_dataset(
        run_cfg, seed=seed, split=split
    )
    accountant = build_accountant(run_cfg, dataset.edge_clients, seed=seed)
    eval_data = dataset.eval_data
    num_classes = int(run_cfg["model"]["num_classes"])
    eval_interval_s = float(run_cfg["training"]["eval_interval_s"])

    curve: list[dict[str, float]] = []
    next_eval_t = 0.0
    initial_model = build_model(num_classes=num_classes, seed=seed)
    curve_model = None
    curve_data = eval_data
    if split == "val" and run_cfg["training"].get("cuda_curve"):
        curve_model = deepcopy(initial_model).cuda()
        curve_data = (eval_data[0].cuda(), eval_data[1].cuda())

    def _checkpoint_hook(model: torch.nn.Module) -> None:
        nonlocal next_eval_t
        if split == "test":
            return
        t_now = accountant.total_time_s
        if t_now + 1e-9 >= next_eval_t:
            if curve_model is not None:
                curve_model.load_state_dict(model.state_dict())
                model = curve_model
            metrics = evaluate_model(model, curve_data, dataset.client_class_dist, num_classes)
            curve.append(
                {
                    "time_s": round(t_now, 2),
                    "wan_mb": round(accountant.wan_bytes / (1024 * 1024), 4),
                    "total_mb": round(accountant.total_bytes / (1024 * 1024), 4),
                    "macro_f1": metrics["macro_f1"],
                    "accuracy": metrics["accuracy"],
                }
            )
            if eval_interval_s > 0:
                while next_eval_t <= t_now + 1e-9:
                    next_eval_t += eval_interval_s

    ctx = RunContext(
        cfg=run_cfg,
        seed=seed,
        client_train=dataset.client_train,
        edge_clients=dataset.edge_clients,
        accountant=accountant,
        initial_model=initial_model,
        _checkpoint_hook=_checkpoint_hook,
    )

    wall_start = time.perf_counter()
    final_model = method_fn(ctx)
    wall_s = time.perf_counter() - wall_start

    # Enforce hard budget ceiling check
    if accountant.total_time_s > accountant.time_budget_s + 1e-6:
        raise RuntimeError(
            f"Method {method_name} exceeded time budget: "
            f"{accountant.total_time_s:.3f}s > {accountant.time_budget_s:.3f}s"
        )

    final_metrics = evaluate_model(final_model, eval_data, dataset.client_class_dist, num_classes)
    # Always score the endpoint on the CPU, including runs with a GPU learning curve.
    if not curve or abs(curve[-1]["time_s"] - round(accountant.total_time_s, 2)) > 0.05:
        curve.append(
            {
                "time_s": round(accountant.total_time_s, 2),
                "wan_mb": round(accountant.wan_bytes / (1024 * 1024), 4),
                "total_mb": round(accountant.total_bytes / (1024 * 1024), 4),
                "macro_f1": final_metrics["macro_f1"],
                "accuracy": final_metrics["accuracy"],
            }
        )
    elif curve_model is not None:
        curve[-1].update(macro_f1=final_metrics["macro_f1"], accuracy=final_metrics["accuracy"])

    # Time to reach 0.75 Macro-F1 (None if never reached)
    time_to_75 = None
    if split == "val" and accountant.cloud_syncs:
        time_to_75 = next((pt["time_s"] for pt in curve if pt["macro_f1"] >= 0.75), None)

    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": method_name,
        "config": run_cfg,
        "split": split,
        "seed": seed,
        "alpha": float(run_cfg["dataset"]["dirichlet_alpha"]),
        "time_budget_s": float(run_cfg["system"]["time_budget_s"]),
        "num_params": count_parameters(initial_model),
        "wall_seconds": round(wall_s, 2),
        "time_to_75_s": time_to_75,
        **final_metrics,
        **accountant.summary(),
        "curve": curve,
    }

    if log_path is not None:
        out = Path(log_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record
