"""Cloud-side tail model averaging using only already charged global updates."""
from __future__ import annotations

import copy
from dataclasses import replace
import torch
from core.model import clone_state
from core.runner import RunContext
from tracks.combined import run_combined


class TailAverage:
    def __init__(self, initial_model: torch.nn.Module, start_time_s: float):
        self.model = copy.deepcopy(initial_model)
        self.start_time_s = start_time_s
        self.count = 0

    def observe(self, model: torch.nn.Module, time_s: float) -> torch.nn.Module:
        if time_s < self.start_time_s:
            return model
        self.count += 1
        if self.count == 1:
            self.model.load_state_dict(clone_state(model.state_dict()))
        else:
            with torch.no_grad():
                for name, average in self.model.state_dict().items():
                    average.add_((model.state_dict()[name] - average) / self.count)
        return self.model


def run_tail_average(
    ctx: RunContext,
    cloud_downlink_bits: int = 32,
    lan_bits: int = 32,
    edge_rounds_per_cloud: int = 3,
) -> torch.nn.Module:
    # Only the cloud's evaluation model is averaged; edge broadcasts and training are unchanged.
    average = TailAverage(ctx.initial_model, .5 * ctx.accountant.time_budget_s)

    def record(model):
        ctx.record_checkpoint(average.observe(model, ctx.accountant.total_time_s))

    training_context = replace(ctx, _checkpoint_hook=record)
    last_model = run_combined(
        training_context, cloud_downlink_bits=cloud_downlink_bits,
        lan_bits=lan_bits, edge_rounds_per_cloud=edge_rounds_per_cloud,
    )
    return average.model if average.count else last_model


def run_combined_tailavg(ctx: RunContext) -> torch.nn.Module:
    return run_tail_average(ctx)


def run_combined_fp16_tailavg(ctx: RunContext) -> torch.nn.Module:
    return run_tail_average(ctx, cloud_downlink_bits=16)


def run_combined_fp16_tailavg_k2(ctx: RunContext) -> torch.nn.Module:
    return run_tail_average(ctx, cloud_downlink_bits=16, edge_rounds_per_cloud=2)


def run_combined_lan16_tailavg(ctx: RunContext) -> torch.nn.Module:
    return run_tail_average(ctx, cloud_downlink_bits=16, lan_bits=16)


def run_combined_lan16_tailavg_k2(ctx: RunContext) -> torch.nn.Module:
    return run_tail_average(ctx, cloud_downlink_bits=16, lan_bits=16, edge_rounds_per_cloud=2)
