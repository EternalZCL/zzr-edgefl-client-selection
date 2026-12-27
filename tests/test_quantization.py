"""Check actual transport size and quantization error, including zero tensors."""

import unittest
from unittest.mock import patch

import torch

from core.model import build_model, clone_state
from core.network import SAMPLE_COUNT_BYTES, build_accountant, dense_bytes, sparse_bytes
from core.runner import RunContext, load_config
from tracks.combined import COMPACT_OPTIONS, run_combined
from tracks.quantization import (
    BroadcastRelay, pack_dense_int4, pack_dense_int8, roundtrip_int4, unpack_dense_int4,
    roundtrip_int8, unpack_dense_int8,
)
from tracks.track_b_compression import _topk_compress


class TestDenseInt4(unittest.TestCase):
    def _two_uploads(self, first, **options):
        """Only the first visit computes a nonzero update."""
        from types import SimpleNamespace
        from unittest.mock import Mock

        initial = torch.nn.Linear(first.numel(), 1, bias=False)
        torch.nn.init.zeros_(initial.weight)
        data = {0: (torch.empty(0), torch.zeros(1, dtype=torch.long))}
        meter = SimpleNamespace(
            client_multipliers={0: 1.0},
            charge_edge_round=Mock(side_effect=[True, True, False]),
            charge_edge_to_cloud_sync=Mock(return_value=True),
        )
        changes = iter([first, torch.zeros_like(first)])
        snapshots = []
        ctx = RunContext(load_config(), 1, data, {0: [0]}, meter, initial,
                         lambda model: snapshots.append(model.weight.detach().clone()))

        def train(model, data, **kwargs):
            return {"weight": model.weight.detach() + next(changes)}

        with patch("tracks.combined.build_model", return_value=torch.nn.Linear(first.numel(), 1, bias=False)), \
             patch("core.local_train.local_sgd_steps", side_effect=train):
            run_combined(
                ctx, clients_per_edge=1, edge_rounds_per_cloud=1, server_momentum=0.0, **options,
            )
        return snapshots

    def test_client_residual_returns_raw_rounding_error_on_next_visit(self):
        snapshots = self._two_uploads(
            torch.tensor([49.0, 3.0]), topk_ratio=1.0, value_bits=32,
            lan_bits=8, lan4="upload", lan_error_feedback=True,
        )
        torch.testing.assert_close(snapshots[1], torch.tensor([[49.0, 4.0]]))
        torch.testing.assert_close(snapshots[2], torch.tensor([[49.0, 3.0]]))

    def test_lookup_preserves_all_squared_level_boundaries(self):
        cuts = torch.tensor([0.5, 2.5, 6.5, 12.5, 20.5, 30.5, 42.5])
        below = torch.nextafter(cuts, torch.zeros_like(cuts))
        above = torch.nextafter(cuts, torch.full_like(cuts, float("inf")))
        magnitudes = torch.cat([below, cuts, above])
        values = torch.cat([magnitudes, -magnitudes, torch.tensor([49.0])])
        template = {"weight": values}
        expected = values.sign() * torch.bucketize(values.abs(), cuts).square()
        actual = unpack_dense_int4(pack_dense_int4(values, template), template)
        self.assertTrue(torch.equal(actual, expected))

    def test_relay_preserves_broadcast_for_each_client_across_reordered_sweeps(self):
        template = {"a": torch.arange(7, dtype=torch.float32)}
        original = template["a"].clone()
        relay = BroadcastRelay(original, template)
        payload_bytes = dense_bytes(template, 4)
        reference = roundtrip_int8(original, template, dense_bytes(template, 8))
        for i in range(4):
            for cid in ([1, 2] if i % 2 else [2, 1]):
                frame_size = payload_bytes if i and cid == 1 else dense_bytes(template, 8)
                self.assertTrue(torch.equal(relay.receive(cid, frame_size), reference))
            model = torch.sin(original + 0.23 * i)
            delta = model - reference
            expected, _ = roundtrip_int4(delta, template, payload_bytes, padded=False)
            reference = reference + expected
            self.assertTrue(torch.equal(relay.broadcast(model, payload_bytes), reference))
        with self.assertRaises(RuntimeError):
            relay.receive(1, payload_bytes - 1)

    def test_masked_uplink_retains_omitted_coordinates_for_the_next_sync(self):
        snapshots = self._two_uploads(
            torch.arange(1, 11, dtype=torch.float32), topk_ratio=0.2,
            uplink_format="dense_int4", wan4_full_frame=True, mask_int4_uplink=True,
        )
        # Sync 1 sends the two largest entries. Sync 2 has zero fresh update,
        # so its two new entries can only come from the unsent residual.
        self.assertEqual(torch.nonzero(snapshots[2][0]).flatten().tolist(), [6, 7, 8, 9])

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
