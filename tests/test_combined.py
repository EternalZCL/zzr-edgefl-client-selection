"""Specific regressions for momentum direction and charged low-precision broadcasts."""
import unittest
import torch
from core.network import SAMPLE_COUNT_BYTES, dense_bytes
from tracks.server_direction import positive_alignment
from tracks.quantization import downlink_state


class CombinedStabilityTests(unittest.TestCase):
    def test_edge_origins_and_weighted_sweep_scale(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from core.runner import RunContext
        from tracks import COMBINED_METHODS
        from tracks.combined import run_combined

        # Three pairs send changes 1, 2 and 4 with pair masses 2, 4 and 6.
        # Check both what the next pair receives and what reaches the server.
        for method, origins, step in [
            ("aligned_polar", [0, 2.5, 7.5], 2.5 * 7),
            ("polar_raw", [0, 1, 3], 2.5 * 7),
            ("polar_raw_mass", [0, 1, 3], 2.5 * 3 * 17 / 6),
            ("polar_common_sum", [0, 0, 0], 2.5 * 3 * 17 / 6),
            ("polar_common", [0, 0, 0], 2.5 * 17 / 6),
        ]:
            with self.subTest(method=method):
                initial = torch.nn.Linear(1, 1, bias=False)
                torch.nn.init.zeros_(initial.weight)
                meter = SimpleNamespace(
                    client_multipliers=dict(enumerate([1, 1, 2.5, 2.5, 6, 6])),
                    max_local_steps_per_sync=40,
                    charge_edge_round=Mock(side_effect=[True, True, True, False]),
                    charge_edge_to_cloud_sync=Mock(return_value=True),
                )
                observed = []

                def train(anchor, data, steps, rng):
                    self.assertEqual(steps, 4)
                    observed.append(float(anchor["weight"].item()))
                    return {"weight": anchor["weight"] + data[0]}

                ctx = RunContext(
                    cfg={"model": {"num_classes": 1}}, seed=1, accountant=meter,
                    client_train={i: (2 ** (i // 2), torch.zeros(1 + i // 2)) for i in range(6)},
                    edge_clients={0: list(range(6))}, initial_model=initial,
                    _checkpoint_hook=lambda model: None,
                )
                batches = iter([{0: [i, i + 1]} for i in (0, 2, 4, 0)])
                options = {**COMBINED_METHODS[method], "decay_server_step": False}
                with patch("tracks.combined.client_batches", return_value=batches), \
                     patch("tracks.combined.build_model", return_value=torch.nn.Linear(1, 1, bias=False)), \
                     patch("tracks.combined.LocalTrainer", return_value=SimpleNamespace(train=train)):
                    output = run_combined(ctx, **options, topk_ratio=1.0, value_bits=32)
                expected = torch.tensor(origins, dtype=torch.float32).repeat_interleave(2)
                torch.testing.assert_close(torch.tensor(observed), expected)
                self.assertAlmostEqual(output.weight.item(), step, places=4)

    def test_deferred_sweep_flushes_edges_absent_from_last_batch(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from core.runner import RunContext
        from tracks import COMBINED_METHODS
        from tracks.combined import run_combined

        initial = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(initial.weight)
        meter = SimpleNamespace(
            client_multipliers=dict(enumerate([1, 1, 2.5, 2.5, 6, 6])),
            max_local_steps_per_sync=40,
            charge_edge_round=Mock(side_effect=[True, True, True, False]),
            charge_edge_to_cloud_sync=Mock(return_value=True),
        )
        ctx = RunContext(
            cfg={"model": {"num_classes": 1}}, seed=1, accountant=meter,
            client_train={i: (1 + 2 * (i // 3), torch.zeros(1 + i // 3)) for i in range(6)},
            edge_clients={0: [0, 1, 2], 1: [3, 4, 5]}, initial_model=initial,
            _checkpoint_hook=lambda model: None,
        )
        batches = iter([{0: [0, 1]}, {0: [2], 1: [3]}, {1: [4, 5]}, {0: [0, 1]}])

        def train(anchor, data, steps, rng):
            return {"weight": anchor["weight"] + data[0]}

        opts = {**COMBINED_METHODS["polar_speed_wan4"], "decay_server_step": False}
        with patch("tracks.combined.client_batches", return_value=batches), \
             patch("tracks.combined.build_model", return_value=torch.nn.Linear(1, 1, bias=False)), \
             patch("tracks.combined.LocalTrainer", return_value=SimpleNamespace(train=train)):
            output = run_combined(ctx, **opts)
        # Edge 0 contributes 1 with mass 3, edge 1 contributes 3 with mass 6.
        self.assertAlmostEqual(output.weight.item(), 2.5 * 3 * (3 + 6 * 3) / 9, places=4)

    def test_conflicting_or_orthogonal_momentum_is_removed(self):
        velocity = torch.tensor([1.0, 0.0])
        self.assertEqual(positive_alignment(velocity, velocity * 2), 1.0)
        self.assertEqual(positive_alignment(velocity, -velocity), 0.0)
        self.assertEqual(positive_alignment(velocity, torch.tensor([0.0, 1.0])), 0.0)
        self.assertEqual(positive_alignment(torch.zeros(2), velocity), 0.0)
        self.assertAlmostEqual(positive_alignment(velocity, torch.tensor([1.0, 1.0])), 2 ** -.5, places=6)

    def test_fp16_is_decoded_and_charged_at_wire_precision(self):
        state = {"weight": torch.tensor([.1234567, -.3456789, 1.234567])}
        decoded = downlink_state(state, 16)
        self.assertTrue(torch.equal(decoded["weight"], state["weight"].half().float()))
        self.assertFalse(torch.equal(decoded["weight"], state["weight"]))
        self.assertEqual(dense_bytes(state, 16), state["weight"].numel() * 2)
        self.assertTrue(torch.equal(downlink_state(state, 32)["weight"], state["weight"]))

    def test_lan_payload_and_both_decoded_directions_reach_training_and_aggregation(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from core.local_train import weighted_average
        from core.runner import RunContext
        from tracks.combined import run_combined

        for bits in (16, 32):
            with self.subTest(bits=bits):
                initial = torch.nn.Linear(3, 1, bias=False)
                with torch.no_grad():
                    initial.weight.copy_(torch.tensor([[.1234567, -.3456789, 1.234567]]))
                uploaded = {"weight": torch.tensor([[.9876543, -.2345678, 1.345678]])}
                accountant = SimpleNamespace(
                    client_multipliers={0: 1.0},
                    charge_edge_round=Mock(side_effect=[True, False]),
                    charge_edge_to_cloud_sync=Mock(return_value=True),
                )
                ctx = RunContext(
                    cfg={"training": {"lr": .05, "batch_size": 2}, "model": {"num_classes": 1}},
                    seed=1, client_train={0: (torch.zeros(2, 3), torch.zeros(2, dtype=torch.long))},
                    edge_clients={0: [0]}, accountant=accountant, initial_model=initial,
                    _checkpoint_hook=lambda model: None,
                )
                expected_anchor = downlink_state(initial.state_dict(), bits)

                def train(model, data, **kwargs):
                    self.assertTrue(torch.equal(model.weight, expected_anchor["weight"]))
                    self.assertTrue(torch.equal(kwargs["anchor_state"]["weight"], expected_anchor["weight"]))
                    return uploaded

                with patch("tracks.combined.build_model", side_effect=lambda **kw: torch.nn.Linear(3, 1, bias=False)), \
                     patch("core.local_train.local_sgd_steps", side_effect=train), \
                     patch("tracks.combined.weighted_average", wraps=weighted_average) as aggregate:
                    run_combined(ctx, clients_per_edge=1, edge_rounds_per_cloud=1, lan_bits=bits)
                call = accountant.charge_edge_round.call_args_list[0]
                expected_bytes = dense_bytes(initial.state_dict(), bits)
                self.assertEqual(call.args, ({0: 10}, expected_bytes, {0: expected_bytes + SAMPLE_COUNT_BYTES}))
                received = aggregate.call_args.args[0][0]["weight"]
                self.assertTrue(torch.equal(received, downlink_state(uploaded, bits)["weight"]))
                self.assertEqual(accountant.charge_edge_to_cloud_sync.call_count, 1)


class TailAverageTests(unittest.TestCase):
    def test_averages_only_after_fixed_time_and_does_not_modify_training_model(self):
        from tracks.temporal_average import TailAverage
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(2)
        average = TailAverage(model, 90)
        self.assertIs(average.observe(model, 89), model)
        average.observe(model, 90)
        with torch.no_grad():
            model.weight.fill_(6)
        output = average.observe(model, 100)
        self.assertEqual(output.weight.item(), 4)
        self.assertEqual(model.weight.item(), 6)
        self.assertEqual(average.count, 2)


if __name__ == "__main__":
    unittest.main()
