"""Choose between two rank-8 deployments before training, using system data only."""

from dataclasses import replace

from core.network import BudgetAccountant, SAMPLE_COUNT_BYTES
from tracks.direct import direct_rounds
from tracks.edge_events import training_events
from tracks.quantization import LowRankUpload, bitmap_bytes, block_bytes, downlink_format
from tracks.scheduling import client_batches, local_step_counts


DIRECT = "direct_pipeline_decay"
GATEWAY = "edge_rank8_ef"
ROUTES = {
    "adaptive": (DIRECT, GATEWAY),
    "adaptive_packed": ("direct_pipeline_packed", "edge_packed"),
    "adaptive_dual": ("direct_pipeline_packed", "edge_dual_rank_k2"),
    "adaptive_service": ("direct_pipeline_packed", "edge_dual_rank_k2"),
}


def plan_topology(
    meter: BudgetAccountant, edges: dict[int, list[int]], seed: int, template: dict,
    wan_budget_bytes: int | None = None, total_budget_bytes: int | None = None, *, policy: str = "adaptive",
) -> dict:
    """Forecast both complete schedules on private clocks. Break ties by WAN volume."""
    n = sum(t.numel() for t in template.values())
    direct_name, gateway_name = ROUTES[policy]
    down = block_bytes(n, downlink_format(2, policy != "adaptive"))
    up = LowRankUpload(template, 8).size + SAMPLE_COUNT_BYTES
    if gateway_name == "edge_dual_rank_k2":
        # Two sites × two pairs matches the direct batch of eight visits.
        rounds = 2
        backhaul = up
    else:
        rounds = 3
        backhaul = bitmap_bytes(n, round(n * 0.15), 8) + SAMPLE_COUNT_BYTES
    steps = local_step_counts(meter, 10, "short")

    def batches():
        return client_batches(
            edges, meter.client_multipliers, seed=seed, sampling="tier_aligned",
            clients_per_edge=2, edge_rounds_per_cloud=3,
        )

    direct = replace(meter, client_participations={})
    gateway = replace(meter, client_participations={})
    # An update completed at t contributes to the deployed version count until the deadline.
    horizon = meter.time_budget_s
    direct_area = gateway_area = 0.0
    for _ in direct_rounds(
        direct, batches(), down, up, pipeline=True,
        wan_budget_bytes=wan_budget_bytes, total_budget_bytes=total_budget_bytes,
    ):
        direct_area += horizon - direct.total_time_s
    for _, _, responding in training_events(
        gateway, batches(), sorted(edges), steps, rounds, down, up, down, backhaul, 2,
        wan_budget_bytes=wan_budget_bytes, total_budget_bytes=total_budget_bytes, clients_per_edge=2,
    ):
        if responding:
            gateway_area += horizon - gateway.total_time_s

    forecasts = {direct_name: direct.summary(), gateway_name: gateway.summary()}
    scores = {name: bill["cloud_syncs"] for name, bill in forecasts.items()}
    if policy == "adaptive_service":
        scores = {direct_name: direct_area / horizon, gateway_name: gateway_area / horizon}
    chosen = max(scores, key=lambda name: (scores[name], -forecasts[name]["wan_mb"]))
    plan = {"chosen": chosen, "forecasts": forecasts}
    if policy == "adaptive_service":
        plan["mean_updates"] = scores
    return plan
