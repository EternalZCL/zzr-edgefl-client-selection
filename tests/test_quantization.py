"""Check actual transport size and quantization error, including zero tensors."""

from itertools import product
import unittest
from unittest.mock import patch

import torch

from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, build_accountant, dense_bytes, sparse_bytes
from core.runner import RunContext, load_config
from tracks.combined import COMPACT_OPTIONS, run_combined
from tracks.quantization import (
    LowRankUpload, block_bytes, broadcast_blocks, pack_bitmap_topk, pack_dense_int4, pack_dense_int8, pack_ternary,
    unpack_bitmap_topk, unpack_dense_int4, unpack_dense_int8, unpack_ternary,
)
from tracks.track_b_compression import _topk_compress


class TestQuantization(unittest.TestCase):
    def test_rejoining_device_uses_its_own_decoded_anchor(self):
        initial = torch.zeros(3)
        received = dict.fromkeys(range(3), initial)
        first = torch.tensor([7.0, 2.25, 0.78])
        second = torch.tensor([7.07, 2.14, 1.35])
        size = block_bytes(3, 4)
        broadcast_blocks(first, [0, 1], received, 4, size, "delta")
        old = unpack_dense_int4(pack_dense_int4(first), 3)
        broadcast_blocks(second, [0, 2], received, 4, size, "delta")
        self.assertTrue(torch.equal(received[0], old + unpack_dense_int4(pack_dense_int4(second - old), 3)))
        self.assertTrue(torch.equal(received[1], old))
        self.assertTrue(torch.equal(received[2], unpack_dense_int4(pack_dense_int4(second), 3)))
        self.assertFalse(torch.equal(received[0], received[2]))

    def test_ternary_last_threshold_excludes_padding_and_charges_both_masks(self):
        delta = torch.zeros(67)
        delta[-3:] = torch.tensor([-2.0, 0.25, 4.0])
        packet = pack_ternary(delta)
        self.assertEqual(len(packet), 2 * 4 + 2 * 9)
        self.assertEqual(len(packet), block_bytes(len(delta), 2))
        delta[-3:] = torch.tensor([-3.0, 0.0, 3.0])
        self.assertTrue(torch.equal(unpack_ternary(packet, len(delta)), delta))

    def test_five_trits_preserve_both_masks_and_partial_groups(self):
        trits = torch.tensor(list(product((0., 1., -1.), repeat=5))).flatten()
        delta = torch.cat([trits, torch.tensor([-2., 1.])])
        packed = pack_ternary(delta, packed=True)
        self.assertEqual(len(packed), block_bytes(len(delta), "trits"))
        self.assertEqual(len(packed), 20 * 4 + 244)
        original = unpack_ternary(pack_ternary(delta), len(delta))
        self.assertTrue(torch.equal(unpack_ternary(packed, len(delta), packed=True), original))

    def test_low_rank_upload_keeps_surrounding_parameters_in_place(self):
        template = build_model(10).state_dict()
        codec = LowRankUpload(template, rank=4)
        delta = torch.zeros(sum(v.numel() for v in template.values()))
        delta[4799], delta[37568] = -1., 2.
        matrix = delta[4800:37568].view(64, 512)
        matrix[:4, :4] = torch.diag(torch.arange(1., 5.))
        packet = codec.pack(delta)
        # 5,514 INT4 values, 87 scales, and 4*(64+512) INT8 factors with 36 scales.
        self.assertEqual(len(packet), 2757 + 87 * 4 + 2304 + 36 * 4)
        torch.testing.assert_close(codec.unpack(packet), delta)

        compact = LowRankUpload(template, rank=4, factor_bits=4)
        self.assertEqual(compact.size, codec.size - 1152)
        torch.testing.assert_close(compact.roundtrip(delta), delta)

    def test_nonfinite_local_update_is_reported_as_divergence_before_factorization(self):
        codec = LowRankUpload(build_model().state_dict(), rank=4)
        delta = torch.zeros(38282)
        delta[codec.start] = torch.nan
        with self.assertRaises(FloatingPointError):
            codec.pack(delta)

    def test_nonfinite_gram_basis_preserves_the_finite_rank_one_update(self):
        codec = LowRankUpload(build_model().state_dict(), rank=4)
        delta = torch.zeros(38282)
        delta[codec.start] = 0.25
        vectors = torch.eye(64)
        vectors[:, -1] = torch.nan
        with patch("torch.linalg.eigh", return_value=(torch.zeros(64), vectors)):
            restored = codec.roundtrip(delta)
        torch.testing.assert_close(restored, delta)

    def test_int4_sign_order_zero_block_and_odd_length(self):
        delta = torch.zeros(131)
        delta[:2] = torch.tensor([-7.0, 7.0])
        delta[128:] = torch.tensor([0.5, -0.25, 1.75])
        packet = pack_dense_int4(delta)
        self.assertEqual(len(packet), 3 * 4 + 66)
        self.assertEqual(packet[12], 0xF1)
        self.assertEqual(packet[-1], 0x0F)
        self.assertTrue(torch.equal(unpack_dense_int4(packet, len(delta)), delta))

    def test_bitmap_keeps_topk_order_and_charges_partial_bytes_and_blocks(self):
        delta = torch.linspace(-1, 1, 141)
        k = 67
        # Selected values straddle both the bitmap padding and a partial INT8 block.
        fp16 = pack_bitmap_topk(delta, k, 16)
        reference, _ = _topk_compress(delta, k / delta.numel(), 16)
        self.assertEqual(len(fp16), 16 + 18 + 2 * k)
        self.assertTrue(torch.equal(unpack_bitmap_topk(fp16), reference))

        int8 = pack_bitmap_topk(delta, k, 8)
        self.assertEqual(len(int8), 16 + 18 + 2 * 4 + k)
        decoded = unpack_bitmap_topk(int8)
        selected = reference != 0
        self.assertTrue(torch.equal(decoded != 0, selected))
        for original, restored in zip(delta[selected].split(64), decoded[selected].split(64), strict=True):
            bound = original.abs().max().item() / 254 + 1e-7
            self.assertLessEqual((restored - original).abs().max().item(), bound)
        zeros = pack_bitmap_topk(torch.zeros_like(delta), k, 8)
        self.assertEqual(len(zeros), len(int8))
        self.assertEqual(unpack_bitmap_topk(zeros).count_nonzero().item(), 0)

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
