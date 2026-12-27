"""Regression check for matching clients and pairs across the timing ablation."""

from itertools import islice, repeat
import unittest

from core.network import BudgetAccountant, build_client_multipliers
from tracks.direct import direct_rounds
from tracks.edge_events import training_events
from tracks.scheduling import client_batches


class TestTierScheduling(unittest.TestCase):
    def test_extra_steps_fit_the_original_batch_and_are_billed(self):
        def one_batch(fill_idle):
            meter = BudgetAccountant(
                time_budget_s=10, base_step_time_s=0.1, max_local_steps_per_sync=8,
                client_multipliers={0: 1, 1: 2.5}, client_to_edge={0: 0, 1: 0},
                lan_uplink_mbps=1, lan_downlink_mbps=1, lan_rtt_s=0,
                wan_uplink_mbps=1, wan_downlink_mbps=1, wan_rtt_s=0.01,
            )
            local, reply = training_events(
                meter, repeat({0: [0, 1]}), [0], {0: 4, 1: 4}, 1,
                10, 5, 40, 20, buffer_size=1, report_budget=1, fill_idle=fill_idle,
            )
            self.assertEqual(reply[2], [0])
            self.assertEqual(sum(local[1][0].values()), meter.total_local_steps)
            return local[1][0], meter.total_time_s, meter.total_bytes

        standard, time, size = one_batch(False)
        self.assertEqual(standard, {0: 4, 1: 4})
        self.assertEqual(one_batch(True), ({0: 8, 1: 4}, time, size))

    def test_report_reservations_balance_sites_without_charging_a_tail(self):
        meter = BudgetAccountant(
            time_budget_s=30, base_step_time_s=0.1, max_local_steps_per_sync=1,
            client_multipliers={0: 1, 1: 1, 2: 6, 3: 6}, client_to_edge={i: i for i in range(4)},
            lan_uplink_mbps=1, lan_downlink_mbps=1, lan_rtt_s=0,
            wan_uplink_mbps=1, wan_downlink_mbps=1, wan_rtt_s=0.01,
        )
        sites = list(range(4))
        events = training_events(
            meter, repeat({e: [e] for e in sites}), sites, dict.fromkeys(sites, 1),
            rounds=3, lan_down=10, lan_up=5, wan_down=40, wan_up=20,
            buffer_size=2, report_budget=12, balance_sites=True,
        )
        reports = [e for _, _, group in events for e in group]
        self.assertEqual(len(reports), 12)
        for start in range(0, 12, 4):
            self.assertEqual(sorted(reports[start:start + 4]), sites)
        self.assertEqual(meter.client_participations, dict.fromkeys(sites, 9))
        self.assertEqual((meter.edge_rounds, meter.lan_bytes, meter.wan_bytes), (36, 540, 720))

    def test_wan_cap_reserves_whole_groups_before_starting_work(self):
        def clock():
            return BudgetAccountant(
                time_budget_s=30, base_step_time_s=0.01, max_local_steps_per_sync=12,
                client_multipliers=dict.fromkeys(range(4), 1), client_to_edge={i: i for i in range(4)},
                lan_uplink_mbps=1, lan_downlink_mbps=1, lan_rtt_s=0,
                wan_uplink_mbps=1, wan_downlink_mbps=1, wan_rtt_s=0.01,
            )

        for cap, groups in [(239, 1), (240, 2)]:
            direct, gateway = clock(), clock()
            list(direct_rounds(
                direct, repeat({0: [0, 1]}), 40, 20, pipeline=True, wan_budget_bytes=cap, local_steps=12,
            ))
            list(training_events(
                gateway, repeat({i: [i] for i in range(4)}), list(range(4)), dict.fromkeys(range(4), 4),
                rounds=3, lan_down=10, lan_up=5, wan_down=40, wan_up=20,
                buffer_size=2, wan_budget_bytes=cap,
            ))
            for meter in (direct, gateway):
                self.assertEqual((meter.cloud_syncs, meter.wan_bytes), (groups, 120 * groups))
                self.assertEqual(meter.total_local_steps, 24 * groups)

        # A site also pays 3 * 15 LAN bytes. One byte short of two complete
        # 210-byte groups, only one group may start even with spare WAN.
        gateway = clock()
        list(training_events(
            gateway, repeat({i: [i] for i in range(4)}), list(range(4)), dict.fromkeys(range(4), 4),
            rounds=3, lan_down=10, lan_up=5, wan_down=40, wan_up=20, buffer_size=2,
            clients_per_edge=1, wan_budget_bytes=240, total_budget_bytes=419,
        ))
        self.assertEqual((gateway.cloud_syncs, gateway.wan_bytes, gateway.total_bytes), (1, 120, 210))

    def test_early_upload_overlaps_training_and_is_paid_without_a_reply(self):
        for budget, expected_replies, expected_bytes in [(.65, 1, 400), (.64, 0, 200)]:
            meter = BudgetAccountant(
                time_budget_s=budget, base_step_time_s=0.1, max_local_steps_per_sync=1,
                client_multipliers={0: 1, 1: 3}, client_to_edge={0: 0, 1: 1},
                lan_uplink_mbps=.008, lan_downlink_mbps=.008, lan_rtt_s=0,
                wan_uplink_mbps=.008, wan_downlink_mbps=.008, wan_rtt_s=.02,
            )
            events = training_events(
                meter, repeat({0: [0], 1: [1]}), [0, 1], {0: 1, 1: 1}, rounds=1,
                lan_down=1, lan_up=1, wan_down=100, wan_up=100, buffer_size=2, eager_upload=True,
            )
            times = [round(meter.total_time_s, 3) for batch, _, _ in events if batch is None]
            self.assertEqual(times, [.222, .422] + [.642] * expected_replies)
            self.assertEqual((meter.cloud_syncs, meter.wan_bytes), (expected_replies, expected_bytes))

    def test_direct_pipeline_uses_the_version_available_when_download_begins(self):
        meter = BudgetAccountant(
            time_budget_s=1.3, base_step_time_s=0.025, max_local_steps_per_sync=4,
            client_multipliers=dict.fromkeys(range(3), 1), client_to_edge=dict.fromkeys(range(3), 0),
            lan_uplink_mbps=1, lan_downlink_mbps=1, lan_rtt_s=0,
            wan_uplink_mbps=0.008, wan_downlink_mbps=0.008, wan_rtt_s=0.02,
        )
        groups = [{0: [cid]} for cid in (0, 1, 2, 2, 2)]
        events = direct_rounds(meter, groups, 100, 200, pipeline=True)
        times = [(round(meter.total_time_s, 3), lag) for _, lag in events]
        # First three downloads leave before any upload returns. Reusing client 2
        # requires the third upload to arrive, so the fourth model is current.
        self.assertEqual(times, [(0.44, 0), (0.64, 1), (0.84, 2), (1.28, 0)])
        self.assertEqual((meter.cloud_syncs, meter.wan_bytes, meter.total_local_steps), (4, 1200, 16))

    def test_shared_downlink_queues_returns_and_charges_only_completed_work(self):
        meter = BudgetAccountant(
            time_budget_s=0.65, base_step_time_s=0.1, max_local_steps_per_sync=1,
            client_multipliers={0: 1, 1: 1}, client_to_edge={0: 0, 1: 1},
            lan_uplink_mbps=0.008, lan_downlink_mbps=0.008, lan_rtt_s=0,
            wan_uplink_mbps=0.008, wan_downlink_mbps=0.008, wan_rtt_s=0.02,
        )
        events = training_events(
            meter, repeat({0: [0], 1: [1]}), [0, 1], {0: 1, 1: 1}, rounds=1,
            lan_down=1, lan_up=1, wan_down=200, wan_up=100, buffer_size=1,
        )
        # Both sites finish at .102 s. The second download waits for the first
        # to leave the wire, while the first site starts another local batch.
        returns = [(round(meter.total_time_s, 3), group) for _, _, group in events if group]
        self.assertEqual(returns, [(0.442, [0]), (0.642, [1])])
        self.assertEqual(meter.client_participations, {0: 2, 1: 1})
        self.assertEqual((meter.total_local_steps, meter.lan_bytes, meter.wan_bytes), (3, 6, 600))

    def test_speed_batches_preserve_slot_sizes_and_skip_idle_edges(self):
        edges = {i: list(range(6 * i, 6 * i + 6)) for i in range(4)}
        speeds = build_client_multipliers(24, [1.0, 2.5, 6.0], seed=41)
        batches, control = [
            client_batches(edges, speeds, seed=41, sampling=mode, clients_per_edge=2,
                           edge_rounds_per_cloud=3)
            for mode in ("speed_batches", "shuffled_slots")
        ]
        for _ in range(3):
            selected, shuffled = list(islice(batches, 3)), list(islice(control, 3))
            for cycle in (selected, shuffled):
                self.assertEqual(sorted(c for b in cycle for g in b.values() for c in g), list(range(24)))
            for b, random_b in zip(selected, shuffled):
                self.assertEqual(sum(map(len, b.values())), 8)
                self.assertEqual(len({speeds[c] for group in b.values() for c in group}), 1)
                self.assertEqual({e: len(g) for e, g in b.items()}, {e: len(g) for e, g in random_b.items()})
                self.assertTrue(all(g and set(g) <= set(edges[e]) for e, g in random_b.items()))
            self.assertTrue(any(len(b) < len(edges) for b in selected))

    def test_split_reports_keep_original_pairs_without_repeating_clients(self):
        edges = {e: list(range(6 * e, 6 * e + 6)) for e in range(4)}
        speeds = build_client_multipliers(24, [1.0, 2.5, 6.0], seed=457)
        original, distinct = [
            list(islice(client_batches(edges, speeds, seed=457, sampling=mode, clients_per_edge=2,
                                       edge_rounds_per_cloud=2), 30))
            for mode in ("tier_aligned", "tier_distinct")
        ]
        for eid in edges:
            for i in range(0, 30, 3):
                self.assertEqual(sorted(b[eid] for b in original[i:i+3]), sorted(b[eid] for b in distinct[i:i+3]))
            for i in range(0, 30, 2):
                self.assertEqual(len(set(distinct[i][eid] + distinct[i+1][eid])), 4)

    def test_alignment_preserves_pairs_and_attains_minimum_wait(self):
        edges = {i: list(range(6 * i, 6 * i + 6)) for i in range(4)}
        speeds = build_client_multipliers(24, [1.0, 2.5, 6.0], seed=1)
        schedules = [
            client_batches(edges, speeds, seed=1, sampling=mode, clients_per_edge=2,
                           edge_rounds_per_cloud=3)
            for mode in ("tier_aligned", "tier_local", "tier_flexible")
        ]
        by_rank = [sorted(speeds[c] for c in pool)[1::2] for pool in edges.values()]
        lower_bound = sum(max(rank) for rank in zip(*by_rank))
        saw_extra_wait = False
        for _ in range(8):
            aligned, local, flexible = [list(islice(stream, 3)) for stream in schedules]
            for eid, pool in edges.items():
                self.assertEqual(sorted(c for batch in aligned for c in batch[eid]), pool)
                self.assertEqual(sorted(c for batch in flexible for c in batch[eid]), pool)
                self.assertEqual(sorted(b[eid] for b in aligned), sorted(b[eid] for b in local))
            for fixed, mixed in zip(aligned, flexible):
                self.assertEqual(
                    max(speeds[c] for pair in fixed.values() for c in pair),
                    max(speeds[c] for pair in mixed.values() for c in pair),
                )
            costs = [
                sum(max(speeds[c] for pair in b.values() for c in pair) for b in cycle)
                for cycle in (aligned, local)
            ]
            self.assertEqual(costs[0], lower_bound)
            saw_extra_wait |= costs[1] > costs[0]
        self.assertTrue(saw_extra_wait)
