"""End-to-end validation of the integrated 5-bit head screen path on the 471-position corpus.

CPU-only phase (HEADSCREEN_CPU_ONLY=1): builds table + saves reference tokens.
GPU phase (default, under probes/harness/ixprobe --lease gpu): runs the Metal CLI path,
compares greedy and softcap+temperature+Gumbel tokens against the CPU reference, and tests
the corrupted-table full-head fallback.
"""
import os
import pathlib
import shutil
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ref"))
from ixref.head_screen import build_table, reference_head_tokens_multi, run_gpu_head, VOCAB  # noqa: E402

model = pathlib.Path("/Users/umang/models/Inkling-2-Mini-Base/model-00001-of-00001.safetensors")
share = pathlib.Path("/private/tmp/claude-501/s/418748911588/scratchpad/papers/share")
work = pathlib.Path(sys.argv[1])
runtime = pathlib.Path(sys.argv[2])
libpath = pathlib.Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
table = work / "table"
refs = work / "refs"
refs.mkdir(exist_ok=True)
gpu_out = work / "gpu"
cpu_only = os.environ.get("HEADSCREEN_CPU_ONLY") == "1"

ys = [np.asarray(np.load(share / n)["y"], dtype=np.float32) for n in ("chat.npz", "prose.npz", "code.npz")]
y = np.concatenate(ys, axis=0)
print(f"corpus positions={len(y)} median_norm={np.median(np.linalg.norm(y, axis=1)):.1f}")

if cpu_only:
    t0 = time.time()
    if not (table / "meta.json").exists():
        meta = build_table(model, table, rows=VOCAB, bits=5)
        print("table", meta)
    print(f"table_ready wall_s={time.time() - t0:.1f}")
    specs = {"greedy": ("greedy", 1.0, 0), "final": ("final", 0.7, 12345)}
    t0 = time.time()
    toks = reference_head_tokens_multi(model, y, specs)
    dt = time.time() - t0
    for label, arr in toks.items():
        np.save(refs / f"{label}.npy", arr)
    print(f"REF both wall_s={dt:.2f} us_per_pos={dt / len(y) * 1e6:.0f}")
    raise SystemExit(0)

if not (table / "meta.json").exists():
    build_table(model, table, rows=VOCAB, bits=5)

results = {}
for label, mode, temp, seed in [("greedy", "greedy", 1.0, 0), ("final", "final", 0.7, 12345)]:
    ref = np.load(refs / f"{label}.npy")
    t0 = time.time()
    out = run_gpu_head(runtime, libpath, table, model, y, gpu_out / label,
                       mode=mode, temperature=temp, seed=seed)
    wall = time.time() - t0
    ok = int(np.sum(out["tokens"] == ref))
    med = int(np.median(out["counts"]))
    mx = int(out["counts"].max())
    fb = int(out["fallback"].sum())
    results[label] = (ok, len(y), med, mx, fb)
    print(f"GPU {label} match={ok}/{len(y)} median={med} max={mx} fallback={fb} wall_s={wall:.2f} us_per_pos={wall / len(y) * 1e6:.0f} | {out['stdout']}")
    if ok != len(y):
        bad = np.where(out["tokens"] != ref)[0][:5]
        print("  mismatches", bad.tolist(), out["tokens"][bad].tolist(), ref[bad].tolist())

# Fallback end-to-end: corrupt one row error -> all positions must fall back and match reference.
fb_table = work / "table_bad"
fb_table.mkdir(exist_ok=True)
for name in ("codes.bin", "scales.bin", "meta.json"):
    dst = fb_table / name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(table / name)
err = np.fromfile(table / "rowerr.bin", dtype=np.float32)
err[0] = np.float32(np.nan)
err.tofile(fb_table / "rowerr.bin")
ref = np.load(refs / "greedy.npy")
out = run_gpu_head(runtime, libpath, fb_table, model, y, gpu_out / "fallback",
                   mode="greedy", temperature=1.0, seed=0)
ok = int(np.sum(out["tokens"] == ref))
fb = int(out["fallback"].sum())
print(f"FALLBACK_GPU match={ok}/{len(y)} fallback={fb}/{len(y)} | {out['stdout']}")
assert all(r[0] == r[1] for r in results.values()), results
assert fb == len(y) and ok == len(y), (fb, ok)
print("E2E_PASS")
