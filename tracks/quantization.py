"""Dense int8 transport: one float32 scale and int32 zero point per tensor."""

from __future__ import annotations

import struct

import numpy as np
import torch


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
