"""Rebuild the P1 predictor from the published adapter and the untouched Instruct file."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

BASE = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
CONFIG = "27dc296ba1e41f5b94e3f06f169b2d090b31eeeb170001cafa76ec745cd0d05f"
ADAPTER = "2539d15f77e6a4b2424d2cdb32bfb6d77a3a005e06cb614f7429fb61a68637cd"
# Independent manifest from p1-instruct-5085246. Covers every element and header offset.
EXPECTED = "e0a93c5c3c8ee8d8b18e3c85cd93b2c7eebf871698ede864ea12799f5165feeb"
NAMES = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv",
         "relative_position_bias": "wr_du", "o_proj": "wo_ud"}


def check(path: Path, expected: str):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path} fingerprint {actual} differs from {expected}")
    print(path.name, actual, flush=True)


def mapped(path: Path):
    with path.open("rb") as file:
        length, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))
    backing = np.memmap(path, mode="r", dtype=np.uint8)

    def read(name):
        info = header[name]
        assert info["dtype"] == "BF16"
        a, b = info["data_offsets"]
        return backing[8+length+a:8+length+b].view("<u2").reshape(info["shape"])
    return read, set(header) - {"__metadata__"}


def fp32(x):
    return (x.astype("<u4") << 16).view("<f4")


def merge(weights: Path, source: Path, dest: Path):
    assert not dest.exists() and os.environ["IX_SCRATCH"] and os.environ["IX_RUN"] == "1"
    check(source / "adapter_config.json", CONFIG)
    check(source / "adapter_model.safetensors", ADAPTER)
    check(weights, BASE)
    cfg = json.loads((source / "adapter_config.json").read_text())
    rank = cfg["r"]
    scale = np.float32(cfg["lora_alpha"] / rank)
    assert rank == 64 and scale == 2 and not cfg["fan_in_fan_out"]
    base, _ = mapped(weights)
    adapt, keys = mapped(source / "adapter_model.safetensors")
    tasks, manifest, cursor = [], {}, 0
    for layer in range(24):
        for name, metal in NAMES.items():
            key = f"base_model.model.model.language_model.layers.{layer}.self_attn.{name}.linear.lora_"
            a, b = [key + s + ".weight" for s in "AB"]
            keys.remove(a)
            keys.remove(b)
            target = f"model.llm.layers.{layer}.attn.{metal}.weight"
            w = base(target)
            m, n = w.shape
            assert adapt(a).shape == (rank, n) and adapt(b).shape == (m, rank)
            manifest[target] = dict(dtype="BF16", shape=[m, n], data_offsets=[cursor, cursor+w.nbytes])
            tasks.append((target, a, b))
            cursor += w.nbytes
    assert not keys and len(tasks) == 120
    header = json.dumps(manifest, separators=(",", ":")).encode("ascii")
    header += b" " * ((-len(header)-8) % 256)
    tmp = dest.with_suffix(".partial")
    with tmp.open("xb") as out:
        out.write(struct.pack("<Q", len(header)) + header)
        for i, (target, a, b) in enumerate(tasks):
            y = fp32(adapt(b)) @ fp32(adapt(a))
            y *= scale
            y += fp32(base(target))
            assert np.isfinite(y).all()
            u = y.view("<u4")
            # BF16 round to nearest even.
            out.write(((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2"))
            if i % 5 == 4:
                time.sleep(0.11)
    check(tmp, EXPECTED)
    tmp.rename(dest)


if __name__ == "__main__":
    merge(*map(Path, sys.argv[1:]))
