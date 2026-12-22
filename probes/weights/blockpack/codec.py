"""CPU block code for the storage experiment in spec/17 and IxSpec.BlockCode."""

import ctypes as ct
import os
from pathlib import Path
import struct

BLOCK_BYTES = 128
GROUP_BLOCKS = 65536
GROUP_BYTES = GROUP_BLOCKS * BLOCK_BYTES
U64 = struct.Struct("<Q")

lib = ct.CDLL(
    os.environ.get("IX_BLOCKPACK_LIB", Path(__file__).with_name("blockpack.dylib"))
)
lib.pack_group.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p]
lib.pack_group.restype = ct.c_size_t
lib.unpack_group.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_size_t, ct.c_void_p]
lib.unpack_group.restype = ct.c_int


def group_count(size):
    if size <= 0 or size % BLOCK_BYTES:
        raise ValueError("expected a non-empty tensor of complete BF16 blocks")
    return (size + GROUP_BYTES - 1) // GROUP_BYTES


def pack(source, size, target):
    """Read one tensor from the current position. Write a standalone seekable blob."""
    groups = group_count(size)
    target.seek(0)
    target.write(U64.pack(size))
    target.write(bytes(U64.size * groups))
    offsets = []
    for start in range(0, size, GROUP_BYTES):
        length = min(size - start, GROUP_BYTES)
        raw = source.read(length)
        if len(raw) != length:
            raise ValueError("truncated source tensor")
        blocks = length // BLOCK_BYTES
        buf = ct.create_string_buffer(length + 4 * blocks)
        used = lib.pack_group(raw, blocks, buf)
        if not used:
            raise ValueError("invalid block group")
        offsets.append(target.tell())
        target.write(memoryview(buf)[:used])
    total = target.tell()
    target.truncate()
    target.seek(U64.size)
    for offset in offsets:
        target.write(U64.pack(offset))
    return total


def unpack(blob):
    """Yield the original tensor bytes one group at a time."""
    total = blob.seek(0, os.SEEK_END)
    blob.seek(0)
    if total < U64.size:
        raise ValueError("missing tensor size")
    (size,) = U64.unpack(blob.read(U64.size))
    groups = group_count(size)
    header = U64.size * (1 + groups)
    if header > total:
        raise ValueError("truncated group table")
    offsets = [U64.unpack(blob.read(U64.size))[0] for _ in range(groups)]
    if offsets[0] != header:
        raise ValueError("invalid first group offset")
    offsets.append(total)
    for i in range(groups):
        length = min(size - i * GROUP_BYTES, GROUP_BYTES)
        blocks = length // BLOCK_BYTES
        count = offsets[i + 1] - offsets[i]
        if not 68 * blocks <= count <= 132 * blocks:
            raise ValueError("invalid encoded group size")
        blob.seek(offsets[i])
        data = blob.read(count)
        raw = ct.create_string_buffer(length)
        if len(data) != count or not lib.unpack_group(data, count, blocks, raw):
            raise ValueError("invalid encoded group")
        yield raw.raw
