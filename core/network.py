"""Cloud-Edge-End network topology, latency model, and uncheatable budget accountant (READ-ONLY)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch


SAMPLE_COUNT_BYTES = 4  # uint32 in each sample-weighted upload


def dense_bytes(state: dict[str, torch.Tensor], bits: int = 32) -> int:
    """Exact payload bytes for dense tensor transmission (bits in {4, 8, 16, 32})."""
    if bits not in (4, 8, 16, 32):
        raise ValueError(f"Unsupported bitwidth: {bits}. Choose from 4, 8, 16, 32.")
    total_params = sum(int(t.numel()) for t in state.values())
    raw = math.ceil(total_params * bits / 8)
    # Integer codecs send scale and zero point. IEEE FP16 and FP32 need neither.
    overhead = 8 * len(state) if bits < 16 else 0
    return raw + overhead


def sparse_bytes(k_nonzero: int, total_params: int, value_bits: int = 32) -> int:
    """Exact payload bytes for sparse Top-K/Rand-K transmission including index overhead."""
    if k_nonzero < 0 or k_nonzero > total_params:
        raise ValueError(f"Invalid k_nonzero={k_nonzero} for total_params={total_params}")
    if value_bits not in (4, 8, 16, 32):
        raise ValueError(f"Unsupported value_bits: {value_bits}")
    if k_nonzero == 0:
        return 8
    # Index cost: uint16 for <=65535 params, uint32 otherwise
    index_bytes = 2 if total_params <= 65535 else 4
    val_bytes = math.ceil(k_nonzero * value_bits / 8)
    idx_bytes = k_nonzero * index_bytes
    header_bytes = 16
    return val_bytes + idx_bytes + header_bytes


def build_client_multipliers(num_clients: int, tiers: list[float], seed: int) -> dict[int, float]:
    """Deterministically assign compute speed multipliers independent of client labels."""
    rng = np.random.default_rng(seed * 7919 + 42)
    ids = list(range(num_clients))
    rng.shuffle(ids)
    multipliers: dict[int, float] = {}
    for pos, cid in enumerate(ids):
        tier_idx = (pos * len(tiers)) // num_clients
        multipliers[cid] = float(tiers[tier_idx])
    return multipliers


@dataclass
class BudgetAccountant:
    """Tracks simulated wall-clock time, WAN/LAN bytes, and local compute steps."""

    time_budget_s: float
    lan_uplink_mbps: float
    lan_downlink_mbps: float
    lan_rtt_s: float
    wan_uplink_mbps: float
    wan_downlink_mbps: float
    wan_rtt_s: float
    base_step_time_s: float
    max_local_steps_per_sync: int
    client_multipliers: dict[int, float]
    client_to_edge: dict[int, int]

    total_time_s: float = 0.0
    compute_time_s: float = 0.0
    lan_comm_time_s: float = 0.0
    wan_comm_time_s: float = 0.0
    wan_bytes: int = 0
    lan_bytes: int = 0
    total_local_steps: int = 0
    cloud_syncs: int = 0
    edge_rounds: int = 0
    client_participations: dict[int, int] = field(default_factory=dict)

    @property
    def total_bytes(self) -> int:
        return self.wan_bytes + self.lan_bytes

    @property
    def remaining_time_s(self) -> float:
        return max(0.0, self.time_budget_s - self.total_time_s)

    def _validate_steps(self, client_steps: dict[int, int]) -> None:
        if not client_steps:
            raise ValueError("client_steps must not be empty")
        for cid, steps in client_steps.items():
            if cid not in self.client_multipliers:
                raise ValueError(f"Unknown client_id: {cid}")
            if steps < 0 or steps > self.max_local_steps_per_sync:
                raise ValueError(
                    f"Client {cid} requested {steps} steps, outside [0, {self.max_local_steps_per_sync}]"
                )

    def _transfer_time_s(self, num_bytes: int, mbps: float, rtt_s: float) -> float:
        if num_bytes < 0:
            raise ValueError("num_bytes cannot be negative")
        if num_bytes == 0:
            return 0.0
        return (num_bytes * 8.0) / (mbps * 1e6) + rtt_s

    def charge_dataset_upload(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        """Centralized reference only: original uint8 images and one uint8 label each."""
        self.wan_bytes += images.numel() + labels.numel()

    def charge_direct_cloud_round(
        self,
        client_steps: dict[int, int],
        downlink_bytes_per_client: int,
        uplink_bytes_by_client: dict[int, int],
    ) -> bool:
        """Charge a traditional 2-tier Client <-> Cloud synchronous round over WAN."""
        self._validate_steps(client_steps)
        if set(uplink_bytes_by_client.keys()) != set(client_steps.keys()):
            raise ValueError("uplink_bytes_by_client keys must match client_steps keys")
        if downlink_bytes_per_client <= 0:
            raise ValueError("downlink_bytes_per_client must be positive")

        n = len(client_steps)
        down_bytes = n * int(downlink_bytes_per_client)
        up_bytes = sum(int(b) for b in uplink_bytes_by_client.values())

        down_time = self._transfer_time_s(down_bytes, self.wan_downlink_mbps, self.wan_rtt_s)
        comp_time = max(
            steps * self.base_step_time_s * self.client_multipliers[cid]
            for cid, steps in client_steps.items()
        )
        up_time = self._transfer_time_s(up_bytes, self.wan_uplink_mbps, self.wan_rtt_s)
        round_time = down_time + comp_time + up_time

        if self.total_time_s + round_time > self.time_budget_s + 1e-9:
            return False

        self.total_time_s += round_time
        self.compute_time_s += comp_time
        self.wan_comm_time_s += down_time + up_time
        self.wan_bytes += down_bytes + up_bytes
        self.total_local_steps += sum(client_steps.values())
        self.cloud_syncs += 1
        for cid in client_steps:
            self.client_participations[cid] = self.client_participations.get(cid, 0) + 1
        return True

    def charge_edge_round(
        self,
        client_steps: dict[int, int],
        downlink_bytes_per_client: int,
        uplink_bytes_by_client: dict[int, int],
    ) -> bool:
        """Charge a Client <-> Edge LAN round (edges run in parallel, sync at slowest active edge)."""
        self._validate_steps(client_steps)
        if set(uplink_bytes_by_client.keys()) != set(client_steps.keys()):
            raise ValueError("uplink_bytes_by_client keys must match client_steps keys")
        if downlink_bytes_per_client <= 0:
            raise ValueError("downlink_bytes_per_client must be positive")

        by_edge: dict[int, list[int]] = {}
        for cid in client_steps:
            eid = self.client_to_edge[cid]
            by_edge.setdefault(eid, []).append(cid)

        edge_times: list[tuple[float, float]] = []
        total_lan_bytes = 0
        for eid, cids in by_edge.items():
            down_b = len(cids) * int(downlink_bytes_per_client)
            up_b = sum(int(uplink_bytes_by_client[c]) for c in cids)
            total_lan_bytes += down_b + up_b
            down_t = self._transfer_time_s(down_b, self.lan_downlink_mbps, self.lan_rtt_s)
            comp_t = max(
                client_steps[c] * self.base_step_time_s * self.client_multipliers[c]
                for c in cids
            )
            up_t = self._transfer_time_s(up_b, self.lan_uplink_mbps, self.lan_rtt_s)
            edge_times.append((comp_t, down_t + up_t))

        slowest_comp, slowest_comm = max(edge_times, key=lambda pair: pair[0] + pair[1])
        round_time = slowest_comp + slowest_comm

        if self.total_time_s + round_time > self.time_budget_s + 1e-9:
            return False

        self.total_time_s += round_time
        self.compute_time_s += slowest_comp
        self.lan_comm_time_s += slowest_comm
        self.lan_bytes += total_lan_bytes
        self.total_local_steps += sum(client_steps.values())
        self.edge_rounds += 1
        for cid in client_steps:
            self.client_participations[cid] = self.client_participations.get(cid, 0) + 1
        return True

    def charge_edge_to_cloud_sync(
        self,
        edge_ids: list[int],
        downlink_bytes_per_edge: int,
        uplink_bytes_by_edge: dict[int, int],
    ) -> bool:
        """Charge an Edge <-> Cloud WAN synchronization step."""
        if not edge_ids:
            raise ValueError("edge_ids must not be empty")
        if set(uplink_bytes_by_edge.keys()) != set(edge_ids):
            raise ValueError("uplink_bytes_by_edge keys must match edge_ids")
        if downlink_bytes_per_edge < 0:
            raise ValueError("downlink_bytes_per_edge cannot be negative")

        down_bytes = len(edge_ids) * int(downlink_bytes_per_edge)
        up_bytes = sum(int(b) for b in uplink_bytes_by_edge.values())
        return self.charge_gateway_transfer(up_bytes, down_bytes, completes_sync=True)

    def charge_gateway_transfer(self, up_bytes: int, down_bytes: int, *, completes_sync: bool) -> bool:
        """Charge a whole exchange or just the delivered part of a buffered exchange."""
        down_t = self._transfer_time_s(down_bytes, self.wan_downlink_mbps, self.wan_rtt_s)
        up_t = self._transfer_time_s(up_bytes, self.wan_uplink_mbps, self.wan_rtt_s)
        sync_time = down_t + up_t

        if self.total_time_s + sync_time > self.time_budget_s + 1e-9:
            return False

        self.total_time_s += sync_time
        self.wan_comm_time_s += sync_time
        self.wan_bytes += down_bytes + up_bytes
        self.cloud_syncs += int(completes_sync)
        return True

    def record_completion(self, event: BudgetAccountant, finished_at: float) -> None:
        """Merge one independently charged event on a clock with overlapping work."""
        if not self.total_time_s <= finished_at <= self.time_budget_s + 1e-9:
            raise ValueError("Event completion outside the remaining simulation window")
        self.total_time_s = finished_at
        self.compute_time_s += event.compute_time_s
        self.lan_comm_time_s += event.lan_comm_time_s
        self.wan_comm_time_s += event.wan_comm_time_s
        self.lan_bytes += event.lan_bytes
        self.wan_bytes += event.wan_bytes
        self.edge_rounds += event.edge_rounds
        self.cloud_syncs += event.cloud_syncs
        self.total_local_steps += event.total_local_steps
        for cid, visits in event.client_participations.items():
            self.client_participations[cid] = self.client_participations.get(cid, 0) + visits

    def summary(self) -> dict[str, float | int]:
        return {
            "total_time_s": round(self.total_time_s, 3),
            "compute_time_s": round(self.compute_time_s, 3),
            "lan_comm_time_s": round(self.lan_comm_time_s, 3),
            "wan_comm_time_s": round(self.wan_comm_time_s, 3),
            "wan_mb": round(self.wan_bytes / (1024 * 1024), 4),
            "lan_mb": round(self.lan_bytes / (1024 * 1024), 4),
            "total_mb": round(self.total_bytes / (1024 * 1024), 4),
            "total_local_steps": self.total_local_steps,
            "cloud_syncs": self.cloud_syncs,
            "edge_rounds": self.edge_rounds,
        }


def build_accountant(cfg: dict, edge_clients: dict[int, list[int]], seed: int) -> BudgetAccountant:
    sys_cfg = cfg["system"]
    num_clients = int(cfg["dataset"]["num_clients"])
    multipliers = build_client_multipliers(num_clients, sys_cfg["compute_multipliers"], seed)
    client_to_edge = {cid: eid for eid, cids in edge_clients.items() for cid in cids}
    return BudgetAccountant(
        time_budget_s=float(sys_cfg["time_budget_s"]),
        lan_uplink_mbps=float(sys_cfg["lan_uplink_mbps"]),
        lan_downlink_mbps=float(sys_cfg["lan_downlink_mbps"]),
        lan_rtt_s=float(sys_cfg["lan_rtt_s"]),
        wan_uplink_mbps=float(sys_cfg["wan_uplink_mbps"]),
        wan_downlink_mbps=float(sys_cfg["wan_downlink_mbps"]),
        wan_rtt_s=float(sys_cfg["wan_rtt_s"]),
        base_step_time_s=float(sys_cfg["base_step_time_s"]),
        max_local_steps_per_sync=int(sys_cfg["max_local_steps_per_sync"]),
        client_multipliers=multipliers,
        client_to_edge=client_to_edge,
    )
