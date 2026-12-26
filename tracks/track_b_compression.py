"""Track B: Communication Compression + Error Feedback (AI-Loop editable).

Starter implementation:
- Top-K sparsification (default 10% largest magnitude parameter deltas) + local Error Feedback
  residual accumulation on Client -> Cloud WAN uplink.
- Honestly charged via `sparse_bytes(k_nonzero, total_params, value_bits=32)`.

AI-Loop exploration ideas:
- Combine Top-K sparsification with 8-bit/16-bit value quantization (`value_bits=8`)
- Layer-wise adaptive sparsity (keep small bias/classifier layers denser)
- Server-side momentum on compressed deltas (EF-FedAvgM)
"""

from __future__ import annotations

import numpy as np
import torch

from core.local_train import local_sgd_steps
from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, dense_bytes, sparse_bytes
from core.runner import RunContext


def _flatten_state(state: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.reshape(-1).to(torch.float32) for v in state.values()])


def _unflatten_like(vec: torch.Tensor, template: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for k, ref in template.items():
        n = ref.numel()
        out[k] = vec[offset : offset + n].reshape(ref.shape).to(ref.dtype)
        offset += n
    return out


def _topk_compress(vec: torch.Tensor, ratio: float, value_bits: int = 32) -> tuple[torch.Tensor, int]:
    if value_bits not in (16, 32):
        raise ValueError("Top-K implements FP16/FP32 only; use an actual codec for other bitwidths")
    total = vec.numel()
    k = max(1, min(total, int(round(total * ratio))))
    if k >= total:
        vals = vec.clone()
        if value_bits == 16:
            vals = vals.to(torch.float16).to(torch.float32)
        return vals, total
    _, top_idx = torch.topk(vec.abs(), k, sorted=False)
    selected_vals = vec[top_idx]
    if value_bits == 16:
        selected_vals = selected_vals.to(torch.float16).to(torch.float32)
    compressed = torch.zeros_like(vec)
    compressed[top_idx] = selected_vals
    return compressed, k


def run_track_b_compression(
    ctx: RunContext,
    topk_ratio: float = 0.10,
    value_bits: int = 16,
    use_error_feedback: bool = True,
) -> torch.nn.Module:
    tr_cfg = ctx.cfg["training"]
    k_clients = int(tr_cfg["clients_per_round"])
    local_steps = int(tr_cfg["local_steps"])
    lr = float(tr_cfg["lr"])
    batch_size = int(tr_cfg["batch_size"])
    num_classes = int(ctx.cfg["model"]["num_classes"])

    global_model = build_model(num_classes=num_classes)
    global_model.load_state_dict(clone_state(ctx.initial_model.state_dict()))
    local_model = build_model(num_classes=num_classes)

    client_ids = sorted(ctx.client_train.keys())
    select_rng = np.random.default_rng(ctx.seed * 31 + 7)
    client_rngs = {cid: torch.Generator().manual_seed(ctx.seed * 1000 + cid) for cid in client_ids}

    template = global_model.state_dict()
    total_params = sum(int(v.numel()) for v in template.values())
    down_bytes = dense_bytes(template, bits=32)
    k_nonzero = max(1, min(total_params, int(round(total_params * topk_ratio))))
    up_compressed_bytes = sparse_bytes(k_nonzero, total_params, value_bits=value_bits)

    residuals = {cid: torch.zeros(total_params, dtype=torch.float32) for cid in client_ids}
    ctx.record_checkpoint(global_model)

    while True:
        selected = sorted(select_rng.choice(client_ids, size=k_clients, replace=False).tolist())
        steps_map = {cid: local_steps for cid in selected}
        up_bytes = dict.fromkeys(selected, up_compressed_bytes + SAMPLE_COUNT_BYTES)
        if not ctx.accountant.charge_direct_cloud_round(steps_map, down_bytes, up_bytes):
            break

        old_state = clone_state(global_model.state_dict())
        old_flat = _flatten_state(old_state)

        weighted_delta = torch.zeros(total_params, dtype=torch.float32)
        total_weight = 0.0

        for cid in selected:
            local_model.load_state_dict(old_state)
            new_state = local_sgd_steps(
                local_model,
                ctx.client_train[cid],
                steps=local_steps,
                lr=lr,
                batch_size=batch_size,
                rng=client_rngs[cid],
            )
            delta = _flatten_state(new_state) - old_flat
            if use_error_feedback:
                delta = delta + residuals[cid]
            sent_delta, _ = _topk_compress(delta, topk_ratio, value_bits=value_bits)
            if use_error_feedback:
                residuals[cid] = delta - sent_delta
            w = float(len(ctx.client_train[cid][1]))
            weighted_delta.add_(sent_delta, alpha=w)
            total_weight += w

        new_flat = old_flat + weighted_delta / max(1.0, total_weight)
        global_model.load_state_dict(_unflatten_like(new_flat, old_state))
        ctx.record_checkpoint(global_model)

    return global_model
