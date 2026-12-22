"""Number formats and weight loading. No model knowledge here."""
import json
import mmap
import struct

import numpy as np

F32 = np.float32


def bf(x):
    """Round f32 to bf16, nearest-even, kept in f32 storage."""
    u = np.ascontiguousarray(x, F32).view(np.uint32)
    # At a tie the lowest retained bit breaks it toward even. Reuse this fresh array.
    rounded = u >> 16
    rounded &= 1
    rounded += 0x7FFF
    rounded += u
    rounded &= 0xFFFF0000
    return rounded.view(F32)


def _round_to_step(a, step):
    return np.round(a / step) * step  # np.round is nearest-even


def e4m3(x):
    """Round to FP8 E4M3, nearest-even, saturating at 448."""
    a = np.abs(x)
    _, ex = np.frexp(a)
    step = np.ldexp(F32(1), np.maximum(ex - 1, -6) - 3)
    return np.copysign(np.minimum(_round_to_step(a, step), F32(448)), x)


def e2m1(x):
    """Round to FP4 E2M1 {0,.5,1,1.5,2,3,4,6}, nearest-even, saturating at 6."""
    a = np.minimum(np.abs(x), F32(6))
    step = np.where(a < 2, F32(0.5), np.where(a < 4, F32(1), F32(2)))
    return np.copysign(_round_to_step(a, step), x)


def quant_nvfp4(x):
    """(Q2) Fake-quantise each row of x to NVFP4 with the four-over-six rule."""
    x = x.astype(F32)
    amax = np.abs(x).max(-1, keepdims=True)
    enc = np.where(amax > 0, F32(1536) / np.where(amax > 0, amax, 1), 0).astype(F32)
    blocks = (x * enc).reshape(*x.shape[:-1], -1, 16)
    peak = np.abs(blocks).max(-1, keepdims=True)

    def attempt(div):
        s = e4m3(np.minimum(peak / F32(div), F32(448)))
        q = np.where(s > 0, e2m1(blocks / np.where(s > 0, s, 1)), 0).astype(F32) * s
        return q, np.abs(q - blocks).sum(-1, keepdims=True)

    q6, err6 = attempt(6)
    q4, err4 = attempt(4)
    return (np.where(err4 < err6, q4, q6).reshape(x.shape) * (amax / F32(1536))).astype(F32)


def quant_mxfp8(x):
    """(X2) Fake-quantise each row of x to MXFP8 in blocks of 32."""
    blocks = x.astype(F32).reshape(*x.shape[:-1], -1, 32)
    m, ex = np.frexp(np.abs(blocks).max(-1, keepdims=True) / F32(448))
    k = np.clip(np.where(m > 0.5, ex, ex - 1), -127, 127)  # ceil(log2)
    return np.ldexp(e4m3(np.ldexp(blocks, -k)), k).astype(F32).reshape(x.shape)


def _e4m3_table():
    b = np.arange(256)
    e, m = (b >> 3) & 15, b & 7
    mag = np.where(e == 0, m * 2.0**-9, (8 + m) * 2.0 ** (e - 10.0))
    return np.where(b & 128, -mag, mag).astype(F32)


def _nibble_pair_table():
    """byte -> two f32 (low nibble first), stored as one u64 for a fast lookup."""
    v = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], F32)
    v = np.concatenate([v, -v])
    b = np.arange(256)
    return np.stack([v[b & 15], v[b >> 4]], 1).astype(F32).copy().view(np.uint64).ravel()


E4M3 = _e4m3_table()
NIBBLES = _nibble_pair_table()


def _scale_blocks(w, scale, block):
    w = w.reshape(*scale.shape, block)
    w *= scale[..., None]
    return w.reshape(scale.shape[0], -1)


def decode_nvfp4(codes, scale, amax, denom):
    """(Q1) One expert matrix [rows, cols] from packed nibbles."""
    # Integer array indexing already allocates a private buffer for scaling.
    w = NIBBLES[codes].view(F32)
    return _scale_blocks(w, E4M3[scale] * F32(amax / denom), 16)


def decode_mxfp8(codes, scale):
    """(X1) One expert matrix [rows, cols] from E4M3 bytes."""
    return _scale_blocks(E4M3[codes], np.ldexp(F32(1), scale.astype(np.int32) - 127), 32)


def widen_bf16(words):
    """Place each BF16 word in the high half of a float, leaving the low half zero."""
    halves = np.zeros((*words.shape, 2), np.uint16)
    halves[..., 1 if np.little_endian else 0] = words
    return halves.view(F32).reshape(words.shape)


class Weights:
    """Read-only view of the safetensors file."""

    DTYPES = {"BF16": np.uint16, "F32": F32, "U8": np.uint8, "F8_E4M3": np.uint8}

    def __init__(self, path):
        with open(path, "rb") as f:
            self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        n = struct.unpack("<Q", self.map[:8])[0]
        self.header, self.base = json.loads(self.map[8 : 8 + n]), 8 + n

    def raw(self, name):
        t = self.header[name]
        a, b = t["data_offsets"]
        kind = self.DTYPES[t["dtype"]]
        n = (b - a) // np.dtype(kind).itemsize
        return np.frombuffer(self.map, kind, n, self.base + a).reshape(t["shape"])

    def __call__(self, name):
        """Tensor as f32."""
        x = self.raw(name)
        return widen_bf16(x) if x.dtype == np.uint16 else x
