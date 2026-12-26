"""Check actual transport size and quantization error, including zero tensors."""

import unittest
from unittest.mock import patch

import torch

from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, build_accountant, dense_bytes, sparse_bytes
from core.runner import RunContext, load_config
from tracks.combined import COMPACT_OPTIONS, run_combined
from tracks.quantization import pack_dense_int8, unpack_dense_int8
from tracks.track_b_compression import _topk_compress


class TestDenseInt8(unittest.TestCase):
    def test_zero_training_delta_does_not_feed_downlink_rounding_back_to_cloud(self):
        cfg = load_config()
        cfg["system"]["time_budget_s"] = 5.0
        edges = {e: list(range(6 * e, 6 * e + 6)) for e in range(4)}
        meter = build_accountant(cfg, edges, seed=1)
        initial = build_model(seed=1)
        data = {i: (torch.empty(0), torch.zeros(1, dtype=torch.long)) for i in range(24)}
        ctx = RunContext(cfg, 1, data, edges, meter, initial, lambda model: None)

        def no_update(model, local_data, **kwargs):
            return clone_state(model.state_dict())

        with patch("tracks.combined.local_sgd_steps", side_effect=no_update):
            output = run_combined(ctx, **COMPACT_OPTIONS)
        self.assertGreaterEqual(meter.cloud_syncs, 2)
        state = initial.state_dict()
        for name, value in output.state_dict().items():
            self.assertTrue(torch.equal(value, state[name]), name)
        size = dense_bytes(state, bits=8)
        n = sum(t.numel() for t in state.values())
        up = sparse_bytes(round(n * 0.15), n, value_bits=16)
        self.assertEqual(meter.lan_bytes, meter.edge_rounds * 8 * (2 * size + SAMPLE_COUNT_BYTES))
        self.assertEqual(meter.wan_bytes, meter.cloud_syncs * 4 * (size + up + SAMPLE_COUNT_BYTES))

    def test_topk_rejects_unimplemented_bitwidth(self) -> None:
        with self.assertRaises(ValueError):
            _topk_compress(torch.tensor([0.1, 0.2]), ratio=0.5, value_bits=8)

    def test_transmitted_bytes_and_per_tensor_error(self) -> None:
        template = {"weight": torch.tensor([[-2.0, -0.013, 0.3, 2.0]]), "bias": torch.tensor([0.001, 0.003]), "zero": torch.zeros(3)}
        vector = torch.cat([t.flatten() for t in template.values()])
        payload = pack_dense_int8(vector, template)
        self.assertEqual(len(payload), dense_bytes(template, bits=8))
        restored = unpack_dense_int8(payload, template)
        offset = 0
        for tensor in template.values():
            error = (restored[offset : offset + tensor.numel()] - tensor.flatten()).abs().max()
            self.assertLessEqual(float(error), float(tensor.abs().max()) / 254 + 1e-7)
            offset += tensor.numel()
        self.assertTrue(torch.equal(restored[-3:], torch.zeros(3)))


if __name__ == "__main__":
    unittest.main()
