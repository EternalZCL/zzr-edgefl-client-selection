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


if __name__ == "__main__":
    unittest.main()
