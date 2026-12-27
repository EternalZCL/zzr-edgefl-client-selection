"""Dense transport for floating-point models and per-tensor integer messages."""

from __future__ import annotations

import struct

import numpy as np
import torch

from core.network import SAMPLE_COUNT_BYTES, dense_bytes


# Nearest of the squared magnitudes 0, 1, 4, ..., 49 in units of the scale.
_INT4_CUTS = np.arange(7, dtype=np.float32)
_INT4_CUTS = (_INT4_CUTS ** 2 + (_INT4_CUTS + 1) ** 2) / 2
_GRID = np.arange(-49, 50)
_INT4_CODES = (7 + np.sign(_GRID) * np.searchsorted(_INT4_CUTS, np.abs(_GRID))).astype(np.uint8)


def pack_dense_int4(
    vector: torch.Tensor, template: dict[str, torch.Tensor], *, frame_bytes: int | None = None
) -> bytes:
    """Concentrate the 15 symmetric levels near zero for long-tailed deltas."""
    header = bytearray()
    raw = vector.numpy()
    scaled = np.empty_like(raw)
    offset = 0
    for ref in template.values():
        stop = offset + ref.numel()
        values = raw[offset:stop]
        maximum = np.abs(values).max()
        scale = maximum / 49 if maximum else 1.0
        np.divide(values, scale, out=scaled[offset:stop])
        header.extend(struct.pack("<fi", scale, 7))
        offset = stop
    # The boundary between k² and (k+1)² is k(k+1)+0.5, always above an
    # even integer. Rounding ties to even exactly matches the smaller-magnitude
    # tie rule. Use one vectorized lookup for the whole packet.
    indices = np.rint(scaled).astype(np.intp) + 49
    codes = np.take(_INT4_CODES, indices, mode="clip")
    if codes.size % 2:
        codes = np.append(codes, np.uint8(0))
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


def roundtrip_int4(
    vector: torch.Tensor,
    template: dict[str, torch.Tensor],
    model_bytes: int,
    *,
    padded: bool,
    sample_count: int | None = None,
) -> tuple[torch.Tensor, int | None]:
    """Upload frames end in a paid uint32 weight. Broadcast frames have no weight."""
    frame = pack_dense_int4(vector, template, frame_bytes=model_bytes if padded else None)
    expected = model_bytes
    if sample_count is not None:
        frame += struct.pack("<I", sample_count)
        expected += SAMPLE_COUNT_BYTES
    if len(frame) != expected:
        raise RuntimeError("Encoded bytes differ from charged bytes")
    count = struct.unpack_from("<I", frame, model_bytes)[0] if sample_count is not None else None
    decoded = unpack_dense_int4(frame[:dense_bytes(template, 4)], template)
    return decoded, count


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


def roundtrip_int8(
    vector: torch.Tensor, template: dict, charged_bytes: int, *, fp32_wire: bool = False
) -> torch.Tensor:
    payload = pack_dense_int8(vector, template)
    decoded = unpack_dense_int8(payload, template)
    if fp32_wire:
        # Rounding-only ablation: transmit the rounded values as full float32
        # messages so that the baseline schedule and communication costs apply.
        payload = decoded.numpy().tobytes()
        decoded = torch.from_numpy(np.frombuffer(payload, dtype=np.float32).copy())
    if len(payload) != charged_bytes:
        raise RuntimeError("Encoded bytes differ from charged bytes")
    return decoded


class BroadcastRelay:
    """Forward each WAN delta to every device in the next complete sweep."""

    def __init__(self, initial: torch.Tensor, template: dict[str, torch.Tensor]):
        self.template = template
        self.previous = {}
        # First visits receive the same paid INT8 model as the reference.
        # The cloud can reproduce this exact base from its initialization.
        self.first = True
        self.payload = pack_dense_int8(initial, template)
        self.base = unpack_dense_int8(self.payload, template)

    def broadcast(self, model: torch.Tensor, charged_bytes: int) -> torch.Tensor:
        self.first = False
        self.payload = pack_dense_int4(model - self.base, self.template)
        if len(self.payload) != charged_bytes:
            raise RuntimeError("Encoded broadcast differs from the WAN bill")
        self.base = self.base + unpack_dense_int4(self.payload, self.template)
        return self.base

    def receive(self, cid: int, charged_bytes: int) -> torch.Tensor:
        packet = self.payload.ljust(charged_bytes, b"\x00")
        if len(packet) != charged_bytes:
            raise RuntimeError("Forwarded broadcast exceeds its LAN bill")
        if self.first:
            self.previous[cid] = unpack_dense_int8(packet, self.template)
        else:
            decoded = unpack_dense_int4(packet[:len(self.payload)], self.template)
            self.previous[cid] = self.previous[cid] + decoded
        return self.previous[cid]


def downlink_state(state: dict[str, torch.Tensor], bits: int) -> dict[str, torch.Tensor]:
    """Full-model LAN messages; the receiver trains or aggregates in FP32."""
    if bits == 32:
        return state
    return {name: value.half().float() for name, value in state.items()}
