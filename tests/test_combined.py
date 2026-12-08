"""Specific regressions for momentum direction and charged low-precision broadcasts."""
import unittest
import torch
from core.network import dense_bytes
from tracks.combined import positive_alignment, downlink_state


class CombinedStabilityTests(unittest.TestCase):
    def test_conflicting_or_orthogonal_momentum_is_removed(self):
        velocity = torch.tensor([1.0, 0.0])
        self.assertEqual(positive_alignment(velocity, velocity * 2), 1.0)
        self.assertEqual(positive_alignment(velocity, -velocity), 0.0)
        self.assertEqual(positive_alignment(velocity, torch.tensor([0.0, 1.0])), 0.0)
        self.assertEqual(positive_alignment(torch.zeros(2), velocity), 0.0)
        self.assertAlmostEqual(positive_alignment(velocity, torch.tensor([1.0, 1.0])), 2 ** -.5, places=6)

    def test_fp16_is_decoded_and_charged_with_shared_metadata(self):
        state = {"weight": torch.tensor([.1234567, -.3456789, 1.234567])}
        decoded = downlink_state(state, 16)
        self.assertTrue(torch.equal(decoded["weight"], state["weight"].half().float()))
        self.assertFalse(torch.equal(decoded["weight"], state["weight"]))
        self.assertEqual(dense_bytes(state, 16), state["weight"].numel() * 2 + 8)
        copied = downlink_state(state, 32)
        self.assertTrue(torch.equal(copied["weight"], state["weight"]))
        self.assertNotEqual(copied["weight"].data_ptr(), state["weight"].data_ptr())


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
