"""A bundle of named float32 tensors in one binary message (the same layout as web/wire.js):

    u32 header bytes | header JSON {"tensors": [{"name", "shape"}, ...]} | zero padding to 4 bytes | float32 data

All numbers are little endian; the tensors' data follow one another in header order.
"""
from __future__ import annotations

import json
import struct

import numpy as np


def header(shapes: dict[str, tuple[int, ...]]) -> bytes:
    """Everything before the tensor data, for tensors of these names and shapes."""
    text = json.dumps({"tensors": [{"name": name, "shape": list(shape)} for name, shape in shapes.items()]}).encode()
    head = struct.pack("<I", len(text)) + text
    return head + b"\0" * (-len(head) % 4)


def pack(tensors: dict[str, np.ndarray]) -> bytes:
    head = header({name: tensor.shape for name, tensor in tensors.items()})
    return head + b"".join(np.ascontiguousarray(t, dtype="<f4").tobytes() for t in tensors.values())


def unpack(message: bytes) -> dict[str, np.ndarray]:
    if len(message) < 4:
        raise ValueError("message too short")
    header_length = struct.unpack("<I", message[:4])[0]
    try:
        header = json.loads(message[4:4 + header_length])
    except ValueError as error:
        raise ValueError(f"bad header: {error}") from None
    at = -(-(4 + header_length) // 4) * 4
    tensors = {}
    for item in header["tensors"]:
        shape = [int(d) for d in item["shape"]]
        if any(d < 0 for d in shape):
            raise ValueError(f"{item['name']}: negative dimension")
        size = int(np.prod(shape)) * 4
        if at + size > len(message):
            raise ValueError(f"{item['name']}: message ends early")
        tensors[item["name"]] = np.frombuffer(message, dtype="<f4", count=size // 4, offset=at).reshape(shape)
        at += size
    if at != len(message):
        raise ValueError("message has bytes after the last tensor")
    return tensors
