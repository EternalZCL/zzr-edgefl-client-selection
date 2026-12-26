"""Cloud-side output averaging using only already charged global updates."""
from __future__ import annotations

import copy

import torch


class TailAverage:
    def __init__(self, initial_model: torch.nn.Module, start_time_s: float):
        self.model = copy.deepcopy(initial_model)
        self.start_time_s = start_time_s
        self.count = 0

    def normalized_weight(self, half_life_updates: float) -> float:
        """Weight the next model by its share of the exponential mass observed so far."""
        retention = 0.5 ** (1 / half_life_updates)
        return (1 - retention) / (1 - retention ** (self.count + 1))

    def observe(
        self, model: torch.nn.Module, time_s: float, *, weight: float | None = None,
    ) -> torch.nn.Module:
        if time_s < self.start_time_s:
            return model
        self.count += 1
        if self.count == 1:
            self.model.load_state_dict(model.state_dict())
        else:
            if weight is None:
                weight = 1.0 / self.count
            current = model.state_dict()
            for name, average in self.model.state_dict().items():
                average.add_(current[name] - average, alpha=weight)
        return self.model
