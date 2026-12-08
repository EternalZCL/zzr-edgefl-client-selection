"""Check actual transport size and quantization error, including zero tensors."""

import unittest

import torch

from core.network import dense_bytes
from tracks.quantization import pack_dense_int8, unpack_dense_int8
from tracks.track_b_compression import _topk_compress


class TestDenseInt8(unittest.TestCase):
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
