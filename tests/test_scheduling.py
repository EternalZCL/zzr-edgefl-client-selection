"""Regression check for matching clients and pairs across the timing ablation."""

from itertools import islice
import unittest

from core.network import build_client_multipliers
from tracks.scheduling import client_batches


class TestTierScheduling(unittest.TestCase):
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
