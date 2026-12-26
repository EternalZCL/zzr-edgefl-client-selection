"""Server-side changes of direction for already aggregated momentum."""

from __future__ import annotations

import torch

from tracks.track_b_compression import _flatten_state, _unflatten_like


def matrix_direction(
    velocity: torch.Tensor,
    template: dict[str, torch.Tensor],
    mode: str,
    trace: dict | None = None,
) -> torch.Tensor:
    """Reshape singular values while preserving each weight's Frobenius norm."""
    if mode not in ("polar", "root"):
        raise ValueError(f"Unknown matrix direction: {mode}")
    direction = _unflatten_like(velocity, template)
    # The raw velocity is the next round's history. Never write through a
    # view in direction, even for the convolutional weights.
    before = after = energy = 0.0
    for name, tensor in direction.items():
        if tensor.ndim < 2:
            continue
        matrix = tensor.flatten(start_dim=1)
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        if s[0] == 0:
            continue
        # Match the usual numerical rank threshold. A zero singular direction
        # should never receive an arbitrary step from the SVD's null space.
        active = s > s[0] * max(matrix.shape) * torch.finfo(s.dtype).eps
        values = active.to(s.dtype) if mode == "polar" else s.sqrt() * active
        values = values * (s.norm() / values.norm())
        direction[name] = ((u * values) @ vh).reshape_as(tensor)
        if trace is not None:
            before += float(s[0].square())
            after += float(values[0].square())
            energy += float(s.square().sum())

    result = _flatten_state(direction)
    if trace is not None and energy:
        trace.update(
            top_energy_before=before / energy,
            top_energy_after=after / energy,
            direction_norm_ratio=float(result.norm() / velocity.norm()),
        )
    return result


def positive_alignment(velocity: torch.Tensor, update: torch.Tensor) -> float:
    """Retain historical momentum in proportion to positive directional agreement."""
    denominator = float(torch.linalg.vector_norm(velocity) * torch.linalg.vector_norm(update))
    if denominator == 0.0:
        return 0.0
    cosine = float(torch.dot(velocity, update)) / denominator
    return max(0.0, min(1.0, cosine))
