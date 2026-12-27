"""Dense model transport and bitmap-encoded sparse edge updates."""

from __future__ import annotations

from functools import partial
import struct
from typing import Literal

import numpy as np
import torch

from core.network import dense_bytes


BITMAP_HEADER = struct.Struct("<4I")  # vector length, selected count, value bits, block size
BLOCK_SIZE = 64
BlockFormat = int | Literal["trits"]
TRIT_WEIGHTS = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
TRIT_CODES = np.array([0, 1, -1], dtype=np.int8)[
    (np.arange(243, dtype=np.uint8)[:, None] // TRIT_WEIGHTS) % 3
]


def _quantize_blocks(values: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    maxima = np.maximum.reduceat(np.abs(values), np.arange(0, len(values), BLOCK_SIZE))
    if not np.isfinite(maxima).all():
        raise FloatingPointError("Non-finite update before block quantization")
    scales = (maxima / limit).astype("<f4")
    scales[scales == 0] = 1
    codes = np.rint(values / np.repeat(scales, BLOCK_SIZE)[:len(values)]).astype(np.int8)
    return scales, codes


def downlink_format(bits: int, pack_trits: bool) -> BlockFormat:
    return "trits" if bits == 2 and pack_trits else bits


def block_bytes(length: int, bits: BlockFormat) -> int:
    scales = 4 * ((length + BLOCK_SIZE - 1) // BLOCK_SIZE)
    if bits == "trits":
        return scales + (length + 4) // 5
    if bits == 2:
        return scales + bits * ((length + 7) // 8)
    if bits == 4:
        return scales + (length + 1) // 2
    if bits == 8:
        return scales + length
    raise ValueError("Block encoding supports 2, 4 or 8 bits")


def pack_ternary(delta: torch.Tensor, *, packed: bool = False) -> bytes:
    length = delta.numel()
    rows = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
    blocks = np.zeros((rows, BLOCK_SIZE), dtype="<f4")
    blocks.ravel()[:length] = delta.numpy()
    magnitude = np.abs(blocks)
    threshold = magnitude.mean(axis=1) * 0.75
    threshold[-1] *= BLOCK_SIZE / (length - (rows - 1) * BLOCK_SIZE)
    if not np.isfinite(threshold).all():
        raise FloatingPointError("Non-finite update before ternary encoding")
    positive = blocks > threshold[:, None]
    negative = blocks < -threshold[:, None]
    active = positive | negative
    count = active.sum(axis=1, dtype=np.float32)
    scales = (magnitude * active).sum(axis=1) / np.maximum(count, 1)
    header = scales.astype("<f4", copy=False).tobytes()
    if packed:
        # Each base-3 digit is 0, +, or -. Five digits fit in one byte (3**5 = 243).
        digits = np.zeros(((length + 4) // 5, 5), dtype=np.uint8)
        digits.ravel()[:length] = active.ravel()[:length].astype(np.uint8) + negative.ravel()[:length]
        return header + (digits @ TRIT_WEIGHTS).tobytes()
    return (
        header
        + np.packbits(positive.ravel()[:length]).tobytes()
        + np.packbits(negative.ravel()[:length]).tobytes()
    )


def unpack_ternary(payload: bytes, length: int, *, packed: bool = False) -> torch.Tensor:
    count = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
    scales = np.frombuffer(payload, "<f4", count=count)
    values = np.frombuffer(payload, np.uint8, offset=scales.nbytes)
    if packed:
        codes = TRIT_CODES[values].ravel()[:length]
    else:
        positive, negative = np.unpackbits(values.reshape(2, -1), axis=1, count=length)
        codes = positive.astype(np.int8) - negative.astype(np.int8)
    return torch.from_numpy(codes * np.repeat(scales, BLOCK_SIZE)[:length])


def pack_dense_int4(delta: torch.Tensor) -> bytes:
    scales, codes = _quantize_blocks(delta.numpy(), 7)
    # An offset of 8 puts signed values in [1, 15]. Zero is reserved for padding.
    codes += 8
    packed = codes[::2].astype(np.uint8)
    packed[:len(codes) // 2] |= codes[1::2].view(np.uint8) << 4
    return scales.tobytes() + packed.tobytes()


def unpack_dense_int4(payload: bytes, length: int) -> torch.Tensor:
    count = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
    scales = np.frombuffer(payload, "<f4", count=count)
    packed = np.frombuffer(payload, np.uint8, offset=scales.nbytes)
    codes = np.empty(2 * len(packed), dtype=np.int8)
    codes[::2] = packed & 15
    codes[1::2] = packed >> 4
    codes -= 8
    return torch.from_numpy(codes[:length] * np.repeat(scales, BLOCK_SIZE)[:length])


def pack_block_int8(delta: torch.Tensor) -> bytes:
    scales, codes = _quantize_blocks(delta.numpy(), 127)
    return scales.tobytes() + codes.tobytes()


def unpack_block_int8(payload: bytes, length: int) -> torch.Tensor:
    count = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
    scales = np.frombuffer(payload, "<f4", count=count)
    codes = np.frombuffer(payload, np.int8, offset=scales.nbytes)
    return torch.from_numpy(codes * np.repeat(scales, BLOCK_SIZE)[:length])


BLOCK_CODECS = {
    2: (pack_ternary, unpack_ternary),
    "trits": (partial(pack_ternary, packed=True), partial(unpack_ternary, packed=True)),
    4: (pack_dense_int4, unpack_dense_int4),
    8: (pack_block_int8, unpack_block_int8),
}


def roundtrip_blocks(delta: torch.Tensor, bits: BlockFormat, charged_bytes: int) -> torch.Tensor:
    pack, unpack = BLOCK_CODECS[bits]
    payload = pack(delta)
    if len(payload) != charged_bytes:
        raise RuntimeError("Block payload size differs from the scheduled transfer")
    return unpack(payload, delta.numel())


def matrix_layout(template: dict[str, torch.Tensor]) -> tuple[int, int, int]:
    """Locate the largest matrix in the shared serialization order."""
    tensors = list(template.values())
    lengths = [v.numel() for v in tensors]
    index = lengths.index(max(lengths))
    rows, cols = tensors[index].shape
    return sum(lengths[:index]), rows, cols


class LowRankUpload:
    """Block-quantized factors for the large classifier update and INT4 everywhere else."""

    def __init__(self, template: dict[str, torch.Tensor], rank: int, factor_bits: int = 8):
        self.start, self.rows, self.cols = matrix_layout(template)
        self.end = self.start + self.rows * self.cols
        self.rank = rank
        self.factor_length = rank * (self.rows + self.cols)
        self.other_length = sum(v.numel() for v in template.values()) - self.rows * self.cols
        self.other_bytes = block_bytes(self.other_length, 4)
        self.pack_factors, self.unpack_factors = BLOCK_CODECS[factor_bits]
        self.size = self.other_bytes + block_bytes(self.factor_length, factor_bits)

    def pack(self, delta: torch.Tensor) -> bytes:
        if not np.isfinite(delta.numpy()).all():
            raise FloatingPointError("Non-finite update before low-rank encoding")
        matrix = delta[self.start:self.end].view(self.rows, self.cols)
        # Only the leading left singular subspace is needed. Diagonalize the smaller Gram matrix.
        _, vectors = torch.linalg.eigh(matrix @ matrix.T)
        basis = vectors.T[-self.rank:]
        # A rank-deficient FP32 Gram matrix can yield NaN eigenvectors even
        # for a finite update. Direct SVD avoids squaring its condition number.
        if not torch.isfinite(basis).all():
            basis = torch.linalg.svd(matrix, full_matrices=False).U[:, :self.rank].T.flip(0)
        factors = torch.cat((basis.flatten(), (basis @ matrix).flatten()))
        other = torch.cat((delta[:self.start], delta[self.end:]))
        return pack_dense_int4(other) + self.pack_factors(factors)

    def unpack(self, payload: bytes) -> torch.Tensor:
        other = unpack_dense_int4(payload[:self.other_bytes], self.other_length)
        factors = self.unpack_factors(payload[self.other_bytes:], self.factor_length)
        split = self.rank * self.rows
        basis = factors[:split].view(self.rank, self.rows)
        projection = factors[split:].view(self.rank, self.cols)
        update = (basis.T @ projection).flatten()
        return torch.cat((other[:self.start], update, other[self.start:]))

    def roundtrip(self, delta: torch.Tensor) -> torch.Tensor:
        payload = self.pack(delta)
        if len(payload) != self.size:
            raise RuntimeError("Low-rank upload length differs from the billed size")
        return self.unpack(payload)


def broadcast_blocks(
    model: torch.Tensor,
    recipients: list[int],
    received: dict[int, torch.Tensor],
    bits: BlockFormat,
    charged_bytes: int,
    target: str,
) -> None:
    """Update only the addressed receivers, relative to each one's last decoded model."""
    if target == "model":
        decoded = roundtrip_blocks(model, bits, charged_bytes)
        for rid in recipients:
            received[rid] = decoded
        return

    # Recipients last served together can share the encoding while paying for separate deliveries.
    decoded_by_anchor = {}
    for rid in recipients:
        previous = received[rid]
        if previous not in decoded_by_anchor:
            decoded_by_anchor[previous] = previous + roundtrip_blocks(model - previous, bits, charged_bytes)
        received[rid] = decoded_by_anchor[previous]


def bitmap_bytes(length: int, k: int, value_bits: int) -> int:
    if value_bits not in (8, 16):
        raise ValueError("Bitmap Top-K supports FP16 or block INT8")
    scales = (k + BLOCK_SIZE - 1) // BLOCK_SIZE if value_bits == 8 else 0
    return BITMAP_HEADER.size + (length + 7) // 8 + k * (value_bits // 8) + 4 * scales


def pack_bitmap_topk(delta: torch.Tensor, k: int, value_bits: int) -> bytes:
    length = delta.numel()
    expected = bitmap_bytes(length, k, value_bits)
    selected = torch.topk(delta.abs(), k, sorted=False).indices
    mask = np.zeros(length, dtype=bool)
    mask[selected.numpy()] = True
    # Both endpoints visit set bits in increasing parameter order, including
    # selected entries whose transmitted value rounds to zero.
    values = delta.numpy()[mask]
    block = BLOCK_SIZE if value_bits == 8 else 0
    header = BITMAP_HEADER.pack(length, k, value_bits, block)
    if value_bits == 16:
        body = values.astype("<f2").tobytes()
    else:
        scales, codes = _quantize_blocks(values, 127)
        body = scales.tobytes() + codes.tobytes()
    payload = header + np.packbits(mask).tobytes() + body
    if len(payload) != expected:
        raise RuntimeError("Bitmap payload size differs from the scheduled upload")
    return payload


def unpack_bitmap_topk(payload: bytes) -> torch.Tensor:
    length, k, bits, block = BITMAP_HEADER.unpack_from(payload)
    offset = BITMAP_HEADER.size
    mask_size = (length + 7) // 8
    packed = np.frombuffer(payload, np.uint8, count=mask_size, offset=offset)
    mask = np.unpackbits(packed, count=length).astype(bool)
    offset += mask_size
    if bits == 16:
        values = np.frombuffer(payload, "<f2", count=k, offset=offset)
    else:
        scales = np.frombuffer(payload, "<f4", count=(k + block - 1) // block, offset=offset)
        codes = np.frombuffer(payload, np.int8, count=k, offset=offset + scales.nbytes)
        values = codes * np.repeat(scales, block)[:k]
    decoded = np.zeros(length, dtype=np.float32)
    decoded[mask] = values
    return torch.from_numpy(decoded)


def pack_dense_int8(vector: torch.Tensor, template: dict[str, torch.Tensor]) -> bytes:
    payload = bytearray()
    source = vector.numpy()
    offset = 0
    for reference in template.values():
        size = reference.numel()
        values = source[offset : offset + size]
        maximum = float(np.abs(values).max())
        scale = maximum / 127.0 if maximum else 1.0
        quantized = np.rint(values / np.float32(scale)).clip(-127, 127).astype(np.int8)
        payload.extend(struct.pack("<fi", scale, 0))
        payload.extend(quantized.tobytes())
        offset += size
    return bytes(payload)


def unpack_dense_int8(payload: bytes, template: dict[str, torch.Tensor]) -> torch.Tensor:
    parts = []
    offset = 0
    for reference in template.values():
        scale, zero_point = struct.unpack_from("<fi", payload, offset)
        offset += 8
        size = reference.numel()
        values = np.frombuffer(payload, dtype=np.int8, count=size, offset=offset).astype(np.float32)
        parts.append((values - zero_point) * np.float32(scale))
        offset += size
    if offset != len(payload):
        raise ValueError("Payload length does not match model template")
    return torch.from_numpy(np.concatenate(parts))


def roundtrip_int8(vector: torch.Tensor, template: dict, charged_bytes: int) -> torch.Tensor:
    payload = pack_dense_int8(vector, template)
    decoded = unpack_dense_int8(payload, template)
    if len(payload) != charged_bytes:
        raise RuntimeError("Encoded bytes differ from charged bytes")
    return decoded


class ClientUpload:
    """One wire format per run, with any quantization residual kept by its owner."""

    def __init__(
        self, template: dict[str, torch.Tensor], bits: int = 4, *,
        rank: int | None = None, factor_bits: int = 8, error_feedback: bool = False,
    ):
        length = sum(v.numel() for v in template.values())
        self.residuals = {} if error_feedback else None
        if rank:
            codec = LowRankUpload(template, rank, factor_bits)
            self.size = codec.size
            self.encode_decode = codec.roundtrip
        elif bits == 8:
            self.size = dense_bytes(template, 8)
            self.encode_decode = partial(roundtrip_int8, template=template, charged_bytes=self.size)
        else:
            self.size = block_bytes(length, bits)
            self.encode_decode = partial(roundtrip_blocks, bits=bits, charged_bytes=self.size)

    def transmit(self, cid: int, delta: torch.Tensor) -> torch.Tensor:
        if self.residuals is not None and cid in self.residuals:
            delta = delta + self.residuals[cid]
        decoded = self.encode_decode(delta)
        if self.residuals is not None:
            self.residuals[cid] = delta - decoded
        return decoded


def downlink_state(state: dict[str, torch.Tensor], bits: int) -> dict[str, torch.Tensor]:
    """Full-model LAN messages; the receiver trains or aggregates in FP32."""
    if bits == 32:
        return state
    return {name: value.half().float() for name, value in state.items()}
