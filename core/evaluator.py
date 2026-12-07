"""Unified model evaluation metrics (READ-ONLY)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    data: tuple[torch.Tensor, torch.Tensor],
    client_class_dist: dict[int, np.ndarray],
    num_classes: int = 10,
    batch_size: int = 512,
) -> dict[str, float]:
    """Compute global Macro-F1, accuracy, loss, worst-20% class F1, and worst-20% client acc."""
    model.eval()
    x_all, y_all = data
    preds_list = []
    total_loss = 0.0
    n = len(y_all)

    for start in range(0, n, batch_size):
        xb = x_all[start : start + batch_size]
        yb = y_all[start : start + batch_size]
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
        preds_list.append(logits.argmax(dim=1).cpu().numpy())

    y_true = y_all.cpu().numpy()
    y_pred = np.concatenate(preds_list, axis=0)

    acc = float((y_pred == y_true).mean())
    per_class_f1 = f1_score(
        y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0.0
    )
    macro_f1 = float(np.mean(per_class_f1))
    k_cls = max(1, int(round(num_classes * 0.2)))
    worst20_class_f1 = float(np.mean(np.sort(per_class_f1)[:k_cls]))

    # Per-class recall on held-out split weighted by each client's local class distribution
    per_class_acc = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        mask = y_true == c
        per_class_acc[c] = float((y_pred[mask] == c).mean()) if mask.any() else 0.0

    client_accs = np.array(
        [float(np.dot(dist, per_class_acc)) for _, dist in sorted(client_class_dist.items())],
        dtype=np.float64,
    )
    k_cli = max(1, int(round(len(client_accs) * 0.2)))
    worst20_client_acc = float(np.mean(np.sort(client_accs)[:k_cli]))

    return {
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(acc, 6),
        "loss": round(total_loss / max(1, n), 6),
        "worst20_class_f1": round(worst20_class_f1, 6),
        "worst20_client_acc": round(worst20_client_acc, 6),
    }
