"""Check actual transport size and quantization error, including zero tensors."""

import unittest
from unittest.mock import patch

import torch

from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, build_accountant, dense_bytes, sparse_bytes
from core.runner import RunContext, load_config
from tracks.combined import COMPACT_OPTIONS, run_combined
from tracks.quantization import (
    pack_dense_int4, pack_dense_int8, roundtrip_int4, unpack_dense_int4, unpack_dense_int8,
)
from tracks.track_b_compression import _topk_compress


class TestDenseInt4(unittest.TestCase):
    def test_signed_levels_cross_tensors_and_pad_once(self):
        template = {"a": torch.tensor([-49., 0., 4.]), "b": torch.tensor([-8., 32., 98.]),
                    "zero": torch.zeros(3)}
        x = torch.cat(list(template.values()))
        payload = pack_dense_int4(x, template)
        self.assertEqual(len(payload), dense_bytes(template, 4))
        self.assertEqual(payload[24:], bytes([0x70, 0x59, 0xEB, 0x77, 0x07]))
        torch.testing.assert_close(unpack_dense_int4(payload, template), x)
        frame = pack_dense_int4(x, template, frame_bytes=len(payload) + 11)
        self.assertEqual(frame, payload + bytes(11))
        with self.assertRaises(ValueError):
            pack_dense_int4(x, template, frame_bytes=len(payload) - 1)
        restored, weight = roundtrip_int4(x, template, len(frame), padded=True, sample_count=19321)
        torch.testing.assert_close(restored, x)
        self.assertEqual(weight, 19321)


class TestDenseInt8(unittest.TestCase):
    def test_zero_training_delta_does_not_feed_downlink_rounding_back_to_cloud(self):
        cfg = load_config()
        cfg["system"]["time_budget_s"] = 10.0
        edges = {e: list(range(6 * e, 6 * e + 6)) for e in range(4)}
        initial = build_model(seed=1)
        data = {i: (torch.empty(0), torch.zeros(1, dtype=torch.long)) for i in range(24)}

        def no_update(model, local_data, **kwargs):
            return clone_state(model.state_dict())

        state = initial.state_dict()
        n = sum(t.numel() for t in state.values())
        up = sparse_bytes(round(n * 0.15), n, value_bits=16)
        for options in (COMPACT_OPTIONS, {"cloud_downlink_bits": 16}):
            with self.subTest(options=options):
                meter = build_accountant(cfg, edges, seed=1)
                ctx = RunContext(cfg, 1, data, edges, meter, initial, lambda model: None)
                with patch("core.local_train.local_sgd_steps", side_effect=no_update):
                    output = run_combined(ctx, **options)
                self.assertGreaterEqual(meter.cloud_syncs, 2)
                for name, value in output.state_dict().items():
                    self.assertTrue(torch.equal(value, state[name]), name)
                lan = dense_bytes(state, options.get("lan_bits", 32))
                down = dense_bytes(state, options["cloud_downlink_bits"])
                self.assertEqual(meter.lan_bytes, meter.edge_rounds * 8 * (2 * lan + SAMPLE_COUNT_BYTES))
                self.assertEqual(meter.wan_bytes, meter.cloud_syncs * 4 * (down + up + SAMPLE_COUNT_BYTES))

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
