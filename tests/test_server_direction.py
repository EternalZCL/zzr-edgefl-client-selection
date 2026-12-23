"""Regression checks for the cloud-only change of direction."""

import unittest

import torch

from tracks.server_direction import matrix_direction
from tracks.track_b_compression import _flatten_state, _unflatten_like


class TestMatrixDirection(unittest.TestCase):
    def test_flatten_channels_preserve_norm_and_ignore_null_space(self):
        template = {
            "conv": torch.diag(torch.tensor([4., 1., 0.])).reshape(3, 1, 1, 3),
            "bias": torch.tensor([.5, -.3, .2]),
            "linear": torch.zeros(2, 3),
        }
        velocity = _flatten_state(template)
        initial = velocity.clone()
        for mode, shape in [("polar", [1., 1., 0.]), ("root", [2., 1., 0.])]:
            output = _unflatten_like(matrix_direction(velocity, template, mode), template)
            expected = torch.diag(torch.tensor(shape))
            expected *= template["conv"].norm() / expected.norm()
            torch.testing.assert_close(output["conv"].flatten(1), expected)
            for key in ("bias", "linear"):
                torch.testing.assert_close(output[key], template[key])
            self.assertTrue(torch.equal(velocity, initial))
