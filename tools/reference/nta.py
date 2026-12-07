"""Writer/reader for the NeDO tensor archive (.nta / .nedow) format.

Layout (all little-endian), mirrored by src/core/tensor_archive.cpp:

    magic    4 bytes  b"NDTA"
    version  u32      1
    count    u32      number of entries
    entries  count x:
        name_len u16, name (utf-8, name_len bytes)
        dtype    u8   (1 = float32, 2 = int32)
        ndim     u8
        dims     u32 x ndim
        data     row-major payload (4 bytes per element)
    crc32    u32      zlib.crc32 of every preceding byte
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"NDTA"
VERSION = 1
DTYPES = {1: np.float32, 2: np.int32}
CODES = {np.dtype(np.float32): 1, np.dtype(np.int32): 2}


def _as_array(value) -> np.ndarray:
    if hasattr(value, "detach"):  # torch tensor, without importing torch here
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.kind == "f":
        return array.astype(np.float32)
    if array.dtype.kind in "iub":
        if array.size and (array.max() > np.iinfo(np.int32).max or array.min() < np.iinfo(np.int32).min):
            raise ValueError("integer tensor does not fit in int32")
        return array.astype(np.int32)
    raise TypeError(f"unsupported dtype {array.dtype}")


def dumps(tensors: dict[str, object]) -> bytes:
    out = bytearray(MAGIC)
    out += struct.pack("<II", VERSION, len(tensors))
    for name, value in tensors.items():
        array = np.ascontiguousarray(_as_array(value))
        encoded = name.encode("utf-8")
        out += struct.pack("<H", len(encoded)) + encoded
        out += struct.pack("<BB", CODES[array.dtype], array.ndim)
        out += struct.pack(f"<{array.ndim}I", *array.shape)
        out += array.astype(array.dtype.newbyteorder("<")).tobytes()
    out += struct.pack("<I", zlib.crc32(out))
    return bytes(out)


def save(path: str | Path, tensors: dict[str, object]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(dumps(tensors))


def loads(data: bytes) -> dict[str, np.ndarray]:
    if len(data) < 16 or data[:4] != MAGIC:
        raise ValueError("not a NeDO tensor archive")
    (crc,) = struct.unpack_from("<I", data, len(data) - 4)
    if zlib.crc32(data[:-4]) != crc:
        raise ValueError("checksum mismatch")
    version, count = struct.unpack_from("<II", data, 4)
    if version != VERSION:
        raise ValueError(f"unsupported version {version}")
    offset = 12
    result = {}
    for _ in range(count):
        (name_len,) = struct.unpack_from("<H", data, offset)
        offset += 2
        name = data[offset : offset + name_len].decode("utf-8")
        offset += name_len
        code, ndim = struct.unpack_from("<BB", data, offset)
        offset += 2
        shape = struct.unpack_from(f"<{ndim}I", data, offset)
        offset += 4 * ndim
        dtype = np.dtype(DTYPES[code]).newbyteorder("<")
        size = int(np.prod(shape)) if ndim else 1
        result[name] = np.frombuffer(data, dtype, size, offset).reshape(shape).copy()
        offset += 4 * size
    return result


def load(path: str | Path) -> dict[str, np.ndarray]:
    return loads(Path(path).read_bytes())
