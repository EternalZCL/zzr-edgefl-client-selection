"""Dense int8 and packed int4 transport with per-tensor scales and zero points."""

from __future__ import annotations

import struct

import numpy as np
import torch


# Nearest of the squared magnitudes 0, 1, 4, ..., 49 in units of the scale.
_INT4_CUTS = np.arange(7, dtype=np.float32)
_INT4_CUTS = (_INT4_CUTS ** 2 + (_INT4_CUTS + 1) ** 2) / 2


def pack_dense_int4(
    vector: torch.Tensor, template: dict[str, torch.Tensor], *, frame_bytes: int | None = None
) -> bytes:
    """Concentrate the 15 symmetric levels near zero for long-tailed deltas."""
    header = bytearray()
    codes = np.zeros(vector.numel() + vector.numel() % 2, dtype=np.uint8)
    offset = 0
    for ref in template.values():
        stop = offset + ref.numel()
        values = vector[offset:stop].numpy()
        maximum = np.abs(values).max()
        scale = maximum / 49 if maximum else 1.0
        level = np.searchsorted(_INT4_CUTS, np.abs(values) / scale)
        codes[offset:stop] = np.where(values < 0, 7 - level, 7 + level)
        header.extend(struct.pack("<fi", scale, 7))
        offset = stop
    # Pair adjacent codes across tensor boundaries, padding only the last byte.
    packed = codes[::2] | (codes[1::2] << 4)
    payload = bytes(header) + packed.tobytes()
    if frame_bytes is None:
        return payload
    if len(payload) > frame_bytes:
        raise ValueError("Reference frame is too small for this int4 payload")
    return payload.ljust(frame_bytes, b"\x00")


def unpack_dense_int4(payload: bytes, template: dict[str, torch.Tensor]) -> torch.Tensor:
    size = sum(t.numel() for t in template.values())
    packed = np.frombuffer(payload, dtype=np.uint8, offset=8 * len(template))
    if packed.size != (size + 1) // 2:
        raise ValueError("Payload length does not match model template")
    codes = np.empty(2 * packed.size, dtype=np.uint8)
    codes[::2], codes[1::2] = packed & 15, packed >> 4
    result = np.empty(size, dtype=np.float32)
    offset = 0
    for i, ref in enumerate(template.values()):
        scale, zero = struct.unpack_from("<fi", payload, 8 * i)
        stop = offset + ref.numel()
        signed = codes[offset:stop].astype(np.float32) - zero
        result[offset:stop] = signed * np.abs(signed) * scale
        offset = stop
    return torch.from_numpy(result)


def pack_dense_int8(vector: torch.Tensor, template: dict[str, torch.Tensor]) -> bytes:
    payload = bytearray()
    offset = 0
    for reference in template.values():
        size = reference.numel()
        values = vector[offset : offset + size]
        maximum = float(values.abs().max())
        scale = maximum / 127.0 if maximum else 1.0
        quantized = torch.round(values / scale).clamp(-127, 127).to(torch.int8)
        payload.extend(struct.pack("<fi", scale, 0))
        payload.extend(quantized.numpy().tobytes())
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
        parts.append((torch.from_numpy(values) - zero_point) * scale)
        offset += size
    if offset != len(payload):
        raise ValueError("Payload length does not match model template")
    return torch.cat(parts)
