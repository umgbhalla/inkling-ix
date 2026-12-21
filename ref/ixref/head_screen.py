"""Fast-packed 5-bit certified output-head screen: table builder + runtime glue.

This is the integration surface for the reference/production head path. It provides:
  - build_table(): quantize the official unembed rows (block-32 fp16 scale, 5-bit codes),
    with a conservative row-error margin covering screen + production f32 dot rounding.
  - run_gpu_head(): invoke the Metal runtime (head_screen_cli) on final hidden states y.
  - reference_head_tokens(): CPU reference full-head greedy / softcap+temperature+Gumbel tokens.

The GPU runtime falls back to the full bf16 head whenever bounds are non-finite or candidate
count exceeds the cap; the Python wrapper exposes fallback flags for auditing.
"""
import hashlib
import json
import pathlib
import struct
import subprocess

import numpy as np

from .formats import F32, Weights

VOCAB = 200058
DEFAULT_BITS = 5
DEFAULT_BLOCK = 32


def unembed_fingerprint(raw, rows):
    """SHA256 of header + fixed 9 x 4 KiB sample of the full unembed tensor bytes.

    Shared with engine/Engine.swift; detects a table built for a different model/tensor.
    """
    rows_total, D = raw.shape
    total = rows_total * D * 2
    flat = raw.reshape(-1)
    h = hashlib.sha256()
    h.update(struct.pack("<III", rows_total, D, rows))
    h.update(b"BF16")
    for i in range(8):
        start = i * (total // 8) // 2
        h.update(flat[start:start + 2048].tobytes())
    h.update(flat[-2048:].tobytes())
    return h.hexdigest()


def build_table(model_path, out_dir, rows=VOCAB, bits=DEFAULT_BITS, chunk=4096, block=DEFAULT_BLOCK):
    """Quantize unembed[0:rows, :] into the fast-packed 5-bit screen table."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w = Weights(model_path)
    raw = w.raw("model.llm.unembed.weight")
    rows_total, D = raw.shape
    assert rows <= rows_total and D % block == 0
    nb = D // block
    L = 2 ** (bits - 1) - 1
    codes_mm = np.memmap(out / "codes.bin", np.uint8, "w+", shape=(rows, nb * 20))
    scales_mm = np.memmap(out / "scales.bin", np.uint16, "w+", shape=(rows, nb))
    err_mm = np.memmap(out / "rowerr.bin", np.float32, "w+", shape=(rows,))
    u = 2.0 ** -24
    gamma = D * u / (1.0 - D * u)
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        r = end - start
        X = (np.asarray(raw[start:end]).astype(np.uint32) << 16).view(np.float32)
        blocks = X.reshape(r * nb, block)
        m = np.abs(blocks).max(axis=1, keepdims=True)
        s32 = (m / F32(L)).astype(np.float32)
        s16 = s32.astype(np.float16)
        s = s16.astype(np.float32)
        safe = np.where(s > 0, s, F32(1.0))
        codes = np.clip(np.rint(blocks / safe), -L, L).astype(np.int8)
        q = (codes.astype(np.float32) * s).reshape(r, D)
        diff = X.astype(np.float64) - q.astype(np.float64)
        e64 = np.sqrt(np.sum(diff * diff, axis=1))
        # Conservative f32 dot-error margin for both screen and production dots.
        nw = np.sqrt(np.sum(X.astype(np.float64) ** 2, axis=1))
        nq = np.sqrt(np.sum(q.astype(np.float64) ** 2, axis=1))
        e64 = e64 + gamma * (nw + nq)
        e32 = e64.astype(np.float32)
        below = e32.astype(np.float64) < e64
        e32 = np.where(below, np.nextafter(e32, np.float32(np.inf)), e32)
        err_mm[start:end] = e32
        packed = np.zeros((r * nb, 20), dtype=np.uint8)
        for j in range(block):
            v = (codes.reshape(-1)[j::block] & 31).astype(np.uint16)
            bitpos = j * bits
            byte = bitpos >> 3
            sh = bitpos & 7
            part = (v << sh).astype(np.uint16)
            packed[:, byte] |= (part & 0xFF).astype(np.uint8)
            if sh + bits > 8:
                packed[:, byte + 1] |= ((part >> 8) & 0xFF).astype(np.uint8)
        codes_mm[start:end] = packed.reshape(r, nb * 20)
        scales_mm[start:end] = s16.reshape(r, nb).view(np.uint16)
    meta = {
        "D": int(D), "rows": int(rows), "nb": int(nb), "bits": int(bits),
        "unembed_fingerprint": unembed_fingerprint(raw, rows),
        "fingerprint_algorithm": "sha256(rows_total,D,rows,'BF16'+8x4KiB at i*total/8 + last 4KiB)",
        "block": int(block), "scale_dtype": "float16",
        "row_stride_bytes": int(nb * 20 + nb * 2),
        "table_bytes": int(rows * (nb * 20 + nb * 2)),
        "certified_margin": "gamma_D*(||w||+||q||) added to rowerr, rounded up; outward kernel/hnorm bounds",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def write_hidden(y, path):
    y = np.ascontiguousarray(y, dtype="<f4")
    pathlib.Path(path).write_bytes(y.tobytes())
    return y.shape


def run_gpu_head(runtime_bin, lib_path, table_dir, model_path, y, out_dir,
                 mode="greedy", temperature=1.0, seed=0):
    """Run the Metal fast-packed screen path over hidden states y [T,D]."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    h_path = out / "h.bin"
    tokens_path = out / "tokens.bin"
    counts_path = out / "counts.bin"
    fallback_path = out / "fallback.bin"
    T, D = write_hidden(y, h_path)
    cmd = [str(runtime_bin), str(lib_path), str(table_dir), str(model_path), str(h_path),
           str(tokens_path), mode, str(temperature), str(seed), str(counts_path), str(fallback_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    tokens = np.fromfile(tokens_path, dtype=np.uint32, count=T)
    counts = np.fromfile(counts_path, dtype=np.uint32, count=T)
    fallback = np.fromfile(fallback_path, dtype=np.uint8, count=T)
    return {"tokens": tokens, "counts": counts, "fallback": fallback, "stdout": res.stdout.strip()}


def _mix_mul(x, c):
    return ((x.astype(np.uint64) * np.uint64(c)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def gumbel_noise(row_ids, pos, seed):
    """Must match head_screen.metal gumbel_noise()."""
    row_ids = np.asarray(row_ids, dtype=np.uint32)
    x = _mix_mul(row_ids, 0x9E3779B9) ^ np.uint32((pos * 0x85EBCA6B) & 0xFFFFFFFF) ^ np.uint32(seed)
    x ^= x >> 16
    x = _mix_mul(x, 0x7FEB352D)
    x ^= x >> 15
    x = _mix_mul(x, 0x846CA68B)
    x ^= x >> 16
    u = ((x >> 8).astype(np.float32) + F32(0.5)) * F32(1.0 / 16777216.0)
    u = np.clip(u, F32(1e-7), F32(0.9999999))
    return (-np.log(-np.log(u))).astype(np.float32)


def reference_head_tokens_multi(model_path, y, specs, rows=VOCAB, chunk=8192):
    """Full-head CPU reference for several (mode, temperature, seed) specs in one pass."""
    w = Weights(model_path)
    raw = w.raw("model.llm.unembed.weight")
    y = np.ascontiguousarray(y, dtype=np.float32)
    T = y.shape[0]
    out = {}
    state = {}
    for label, spec in specs.items():
        mode, temperature, seed = spec
        out[label] = np.zeros(T, dtype=np.uint32)
        state[label] = (mode, F32(1.0 / F32(temperature)), seed,
                        np.full(T, -np.inf, dtype=np.float64),
                        np.zeros(T, dtype=np.int64))
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        W = (np.asarray(raw[start:end]).astype(np.uint32) << 16).view(np.float32)
        logits = y @ W.T
        cap = F32(30.0) * np.tanh(logits / F32(30.0))
        ids = np.arange(start, end, dtype=np.uint32)
        rows_t = np.arange(T)
        for label, (mode, invT, seed, best, best_id) in state.items():
            if mode == "final":
                score = np.empty_like(cap)
                for t in range(T):
                    score[t] = cap[t] * invT + gumbel_noise(ids, t, seed)
            else:
                score = cap
            j = np.argmax(score, axis=1)
            vals = score[rows_t, j].astype(np.float64)
            better = vals > best
            best[better] = vals[better]
            best_id[better] = start + j[better]
    for label in specs:
        out[label] = state[label][4].astype(np.uint32)
    return out


def reference_head_tokens(model_path, y, mode="greedy", temperature=1.0, seed=0,
                          rows=VOCAB, chunk=8192):
    """Full-head CPU reference over the official unembed rows (softcap 30*tanh(logit/30))."""
    return reference_head_tokens_multi(
        model_path, y, {"x": (mode, temperature, seed)}, rows=rows, chunk=chunk)["x"]
