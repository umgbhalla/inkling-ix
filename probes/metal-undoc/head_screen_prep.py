"""Prepare a 5-bit (block-32, fp16 scale) certified-screen head table + real activations.

CPU-only (no Metal). Writes h.bin, codes.bin, scales.bin, rowerr.bin, meta.json into outdir.
Quantizer: per 32-weight block, m=max|x|; s=float16(m/(2^(bits-1)-1)); code=rint(x/s)
clipped to [-L,L]; stored q=code*float32(s); rowerr = rounded-up float32 L2 ||w-q||.
"""
import argparse
import json
import pathlib
import struct

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("model", type=pathlib.Path)
ap.add_argument("npz", type=pathlib.Path, nargs="+")
ap.add_argument("out", type=pathlib.Path)
ap.add_argument("--bits", type=int, default=5)
ap.add_argument("--rows", type=int, default=200058)
ap.add_argument("--chunk", type=int, default=4096)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

# h: real final normalized hidden states, float32 [T,2304], bf16-exact values
hs = [np.asarray(np.load(p)["y"], dtype=np.float32) for p in args.npz]
h = np.concatenate(hs, axis=0)
T, D = h.shape
h.astype("<f4").tofile(args.out / "h.bin")

path = args.model
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n
key = [k for k in hdr if k.endswith("unembed.weight")]
assert len(key) == 1, key
k = key[0]
a, b = hdr[k]["data_offsets"]
assert hdr[k]["dtype"] == "BF16"
rows_total, cols = hdr[k]["shape"]
assert cols == D and rows_total >= args.rows
mm = np.memmap(path, np.uint16, "r", offset=base + a, shape=(rows_total, cols))

bits = args.bits
L = 2 ** (bits - 1) - 1
B = 32
nb = D // B
rows = args.rows
assert D % B == 0

codes_f = args.out / "codes.bin"
scales_f = args.out / "scales.bin"
err_f = args.out / "rowerr.bin"
codes_mm = np.memmap(codes_f, np.uint8, "w+", shape=(rows, nb * 20))
scales_mm = np.memmap(scales_f, np.uint16, "w+", shape=(rows, nb))
err_mm = np.memmap(err_f, np.float32, "w+", shape=(rows,))

for start in range(0, rows, args.chunk):
    end = min(rows, start + args.chunk)
    r = end - start
    X = (np.asarray(mm[start:end]).astype(np.uint32) << 16).view(np.float32)
    blocks = X.reshape(r * nb, B)
    m = np.abs(blocks).max(axis=1, keepdims=True)
    s32 = (m / np.float32(L)).astype(np.float32)
    s16 = s32.astype(np.float16)
    s = s16.astype(np.float32)
    safe = np.where(s > 0, s, np.float32(1.0))
    codes = np.clip(np.rint(blocks / safe), -L, L).astype(np.int8)
    q = (codes.astype(np.float32) * s).reshape(r, D)
    diff = X.astype(np.float64) - q.astype(np.float64)
    e64 = np.sqrt(np.sum(diff * diff, axis=1))
    # Conservative f32 dot-error margin (Higham gamma_D) for both screen dot (q) and
    # production dot (w): |fl(h.q)-fl_prod(h.w)| <= ||h||*(||w-q|| + gamma_D*(||q||+||w||)).
    u = 2.0 ** -24
    gamma = D * u / (1.0 - D * u)
    nw = np.sqrt(np.sum(X.astype(np.float64) ** 2, axis=1))
    nq = np.sqrt(np.sum(q.astype(np.float64) ** 2, axis=1))
    e64 = e64 + gamma * (nw + nq)
    e32 = e64.astype(np.float32)
    # outward round: stored error must be >= true error
    lo = e32.astype(np.float64) < e64
    e32 = np.where(lo, np.nextafter(e32, np.float32(np.inf)), e32)
    err_mm[start:end] = e32
    u = (codes.reshape(-1) & 31).astype(np.uint16)
    packed = np.zeros((r * nb, 20), dtype=np.uint8)
    for j in range(B):
        v = u[j::B].astype(np.uint16)
        bitpos = j * bits
        byte = bitpos >> 3
        sh = bitpos & 7
        part = (v << sh).astype(np.uint16)
        packed[:, byte] |= (part & 0xFF).astype(np.uint8)
        if sh + bits > 8:
            packed[:, byte + 1] |= ((part >> 8) & 0xFF).astype(np.uint8)
    codes_mm[start:end] = packed.reshape(r, nb * 20)
    scales_mm[start:end] = s16.reshape(r, nb).view(np.uint16)
    if start % (args.chunk * 8) == 0:
        print(f"prep {start}/{rows}", flush=True)

meta = {
    "T": int(T), "D": int(D), "rows": int(rows), "nb": int(nb), "bits": int(bits),
    "scale_dtype": "float16", "block": int(B),
    "row_stride_bytes": int(nb * 20 + nb * 2), "table_bytes": int(rows * (nb * 20 + nb * 2)),
    "h_median_norm": float(np.median(np.linalg.norm(h, axis=1))),
    "certified_margin": "gamma_D*(||w||+||q||) added to rowerr, rounded up; kernel rounds E/low/high outward; hnorm not formally interval",
}
(args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta))
