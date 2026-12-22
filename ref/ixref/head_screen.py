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

from .formats import F32, Weights, widen_bf16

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


def _row_errors(w, q, gamma):
    """Outward error per row, including f32 rounding in both dot products."""
    scratch = np.subtract(w, q, dtype=np.float64)

    def norms(x):
        np.square(x, dtype=np.float64, out=scratch)
        return np.sqrt(np.sum(scratch, axis=1))

    # Consume the difference before reusing its storage for the other squares.
    error = norms(scratch)
    error += gamma * (norms(w) + norms(q))
    bound = error.astype(F32)
    return np.where(bound < error, np.nextafter(bound, F32(np.inf)), bound)


def _quantize_rows(w, block, limit, gamma):
    """Reuse the absolute values buffer for quantization and reconstruction."""
    blocks = w.reshape(-1, block)
    work = np.abs(blocks)
    scale = (work.max(axis=1, keepdims=True) / F32(limit)).astype(np.float16)
    s = scale.astype(F32)
    np.divide(blocks, np.where(s > 0, s, F32(1)), out=work)
    np.rint(work, out=work)
    np.clip(work, -limit, limit, out=work)
    codes = work.astype(np.int8)
    np.multiply(codes, s, out=work)
    return codes, scale, _row_errors(w, work.reshape(w.shape), gamma)


def _pack_codes(codes, bits):
    """Encode each signed block in little-endian order for head_screen5f."""
    block = codes.shape[1]
    if bits == 5 and block == 32:
        # Each group of eight codes ends on a byte boundary. Match one Metal
        # lane and write each whole byte once. The shifts operate on uint8.
        a, b, c, d, e, f, g, h = (codes.view(np.uint8) & 31).reshape(-1, 8).T
        out = np.empty((len(a), 5), dtype=np.uint8)
        out[:, 0] = a | (b << 5)
        out[:, 1] = (b >> 3) | (c << 2) | (d << 7)
        out[:, 2] = (d >> 1) | (e << 4)
        out[:, 3] = (e >> 4) | (f << 1) | (g << 6)
        out[:, 4] = (g >> 2) | (h << 3)
        return out.reshape(-1, 20)

    # Keep the existing layout and zero padding for experimental parameters.
    packed = np.zeros((len(codes), 20), dtype=np.uint8)
    for j in range(block):
        byte, shift = divmod(j * bits, 8)
        part = (codes[:, j] & 31).astype(np.uint16) << shift
        packed[:, byte] |= (part & 255).astype(np.uint8)
        if shift + bits > 8:
            packed[:, byte + 1] |= (part >> 8).astype(np.uint8)
    return packed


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
        codes, s16, errors = _quantize_rows(widen_bf16(raw[start:end]), block, L, gamma)
        err_mm[start:end] = errors
        codes_mm[start:end] = _pack_codes(codes, bits).reshape(r, nb * 20)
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
        W = widen_bf16(raw[start:end])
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
