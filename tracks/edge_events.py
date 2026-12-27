"""Drive the same training code from global rounds or independent site clocks."""

from __future__ import annotations

from dataclasses import replace
from heapq import heappop, heappush
from itertools import count, tee

from core.network import BudgetAccountant


def training_events(
    meter: BudgetAccountant, schedule, edges: list[int], steps: dict[int, int],
    rounds: int, lan_down: int, lan_up: int, wan_down: int, wan_up: int,
    buffer_size: int | None, sync_first_half: bool = False, report_budget: int | None = None,
    balance_sites: bool = False, eager_upload: bool = False,
    wan_budget_bytes: int | None = None, total_budget_bytes: int | None = None,
    clients_per_edge: int | None = None, fill_idle: bool = False,
):
    """Local events carry the exact client step counts charged at launch."""
    if buffer_size is None:
        while True:
            for batch in range(rounds):
                selected = {eid: {c: steps[c] for c in group} for eid, group in next(schedule).items()}
                work = {c: n for group in selected.values() for c, n in group.items()}
                if not meter.charge_edge_round(work, lan_down, dict.fromkeys(work, lan_up)):
                    return
                yield batch, selected, []
            if not meter.charge_edge_to_cloud_sync(edges, wan_down, dict.fromkeys(edges, wan_up)):
                return
            yield None, {}, edges

    if not 1 <= buffer_size <= len(edges):
        raise ValueError("Buffer size must be between one and the number of sites")
    # Reserve all transfers for each admitted site, including LAN work that
    # may still be in flight when another site delivers its report.
    group = len(edges) if balance_sites else buffer_size
    per_site = wan_up + wan_down
    if wan_budget_bytes is not None:
        report_budget = wan_budget_bytes // (group * per_site) * group
    if total_budget_bytes is not None:
        if clients_per_edge is None:
            raise ValueError("A total traffic cap requires the LAN batch size")
        per_site += rounds * clients_per_edge * (lan_up + lan_down)
        capacity = total_budget_bytes // (group * per_site) * group
        report_budget = capacity if report_budget is None else min(report_budget, capacity)
    if balance_sites and (len(edges) % buffer_size or (report_budget and report_budget % len(edges))):
        raise ValueError("Balanced sweeps require whole buffers and a whole number of site sweeps")
    # Each site's nth batch matches its nth synchronous batch, regardless of arrival order.
    streams = dict(zip(edges, tee(schedule, len(edges))))
    empty = replace(meter, client_participations={})
    events = []
    serial = count()
    launched = dict.fromkeys(edges, 0)

    def launch_local(eid, batch):
        # A report consumes all of its local batches. Reserve it before the first
        # batch so the last cloud update leaves no paid work in flight.
        if batch == 0 and report_budget is not None:
            if sum(launched.values()) == report_budget:
                return
            if balance_sites and launched[eid] == report_budget // len(edges):
                return
            launched[eid] += 1
        clients = next(streams[eid])[eid]
        cost = replace(empty, client_participations={})
        work = {c: steps[c] for c in clients}
        if fill_idle:
            speed = meter.client_multipliers
            duration = max(n * speed[c] for c, n in work.items())
            for c, n in work.items():
                if 2 * n * speed[c] <= duration and 2 * n <= meter.max_local_steps_per_sync:
                    work[c] = 2 * n
        if not cost.charge_edge_round(work, lan_down, dict.fromkeys(work, lan_up)):
            return
        end = meter.total_time_s + cost.total_time_s
        if end <= meter.time_budget_s + 1e-9:
            heappush(events, (end, next(serial), cost, batch, {eid: work}, []))

    for eid in edges:
        launch_local(eid, 0)
    target = len(edges) if sync_first_half else buffer_size
    waiting = []
    submitted = set()
    up_free = down_free = 0.0
    while events:
        end, _, cost, batch, selected, responding = heappop(events)
        meter.record_completion(cost, end)
        yield batch, selected, responding

        if responding:
            if end >= meter.time_budget_s / 2:
                target = buffer_size
            for eid in responding:
                launch_local(eid, 0)
            continue
        eid = next(iter(selected))
        if batch is not None:
            if batch + 1 < rounds:
                launch_local(eid, batch + 1)
                continue
            if eager_upload:
                # A report may arrive and be charged even if its group never receives a reply.
                up_free = max(end, up_free) + wan_up * 8 / (meter.wan_uplink_mbps * 1e6)
                arrival = up_free + meter.wan_rtt_s
                if arrival <= meter.time_budget_s + 1e-9:
                    cost = replace(empty, client_participations={})
                    cost.charge_gateway_transfer(wan_up, 0, completes_sync=False)
                    heappush(events, (arrival, next(serial), cost, None, {eid: {}}, []))
                continue
        waiting.append(eid)
        while len(waiting) >= target:
            # An optional participation quota applies at admission to the group.
            eligible = [e for e in waiting if e not in submitted]
            if len(eligible) < target:
                break
            group = sorted(eligible[:target])
            waiting = [e for e in waiting if e not in group]
            if balance_sites:
                submitted.update(group)
                if len(submitted) == len(edges):
                    submitted.clear()
            cost = replace(empty, client_participations={})
            # FIFO on each shared direction. Propagation does not occupy the wire.
            if eager_upload:
                ready = end
                cost.charge_gateway_transfer(0, len(group) * wan_down, completes_sync=True)
            else:
                if not cost.charge_edge_to_cloud_sync(group, wan_down, dict.fromkeys(group, wan_up)):
                    continue
                up_wire = len(group) * wan_up * 8 / (meter.wan_uplink_mbps * 1e6)
                up_free = max(end, up_free) + up_wire
                ready = up_free + meter.wan_rtt_s
            down_wire = len(group) * wan_down * 8 / (meter.wan_downlink_mbps * 1e6)
            down_free = max(ready, down_free) + down_wire
            returned = down_free + meter.wan_rtt_s
            if returned <= meter.time_budget_s + 1e-9:
                heappush(events, (returned, next(serial), cost, None, {}, group))
