"""Specific regressions for momentum direction and charged low-precision broadcasts."""
import unittest
import torch
from core.network import SAMPLE_COUNT_BYTES, dense_bytes
from tracks.server_direction import positive_alignment
from tracks.quantization import downlink_state


class CombinedStabilityTests(unittest.TestCase):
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
        copied = downlink_state(state, 32)
        self.assertTrue(torch.equal(copied["weight"], state["weight"]))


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
                     patch("tracks.combined.local_sgd_steps", side_effect=train), \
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
