"""Engine-style harness E2E: validate engine/kernels/head_screen.metal on the 471-position corpus.

CPU phase: HEADSCREEN_CPU_ONLY=1 python head_screen_engine_e2e.py WORK PROBE LIB
GPU phase (under ixprobe): python head_screen_engine_e2e.py WORK PROBE LIB
"""
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ref"))
from ixref.head_screen import build_table, reference_head_tokens_multi, VOCAB  # noqa: E402

model = pathlib.Path("/Users/umang/models/Inkling-2-Mini-Base/model-00001-of-00001.safetensors")
share = pathlib.Path("/private/tmp/claude-501/s/418748911588/scratchpad/papers/share")
work = pathlib.Path(sys.argv[1])
probe = pathlib.Path(sys.argv[2])
libpath = pathlib.Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
table = work / "table"
refs = work / "refs"
out = work / "engine"
refs.mkdir(exist_ok=True)
out.mkdir(exist_ok=True)
y = np.concatenate([np.asarray(np.load(share / n)["y"], dtype=np.float32)
                    for n in ("chat.npz", "prose.npz", "code.npz")], axis=0)
hbin = work / "h.bin"
np.ascontiguousarray(y, dtype="<f4").tofile(hbin)

if os.environ.get("HEADSCREEN_CPU_ONLY") == "1":
    t0 = time.time()
    if not (table / "meta.json").exists():
        print("table", build_table(model, table, rows=VOCAB, bits=5))
    print(f"table_ready wall_s={time.time() - t0:.1f}")
    t0 = time.time()
    toks = reference_head_tokens_multi(model, y, {"greedy": ("greedy", 1.0, 0)})
    dt = time.time() - t0
    np.save(refs / "greedy.npy", toks["greedy"])
    print(f"REF greedy wall_s={dt:.2f} us_per_pos={dt / len(y) * 1e6:.0f}")
    raise SystemExit(0)

if not (table / "meta.json").exists():
    build_table(model, table, rows=VOCAB, bits=5)
ref = np.load(refs / "greedy.npy")
for label, tdir in [("normal", table)]:
    tp, cp, fp = out / f"{label}.tokens", out / f"{label}.counts", out / f"{label}.fallback"
    res = subprocess.run([str(probe), str(libpath), str(tdir), str(model), str(hbin),
                          str(tp), str(cp), str(fp)], capture_output=True, text=True, check=True)
    toks = np.fromfile(tp, dtype=np.uint32, count=len(y))
    counts = np.fromfile(cp, dtype=np.uint32, count=len(y))
    fb = np.fromfile(fp, dtype=np.uint8, count=len(y))
    ok = int(np.sum(toks == ref))
    print(f"ENGINE_GPU {label} match={ok}/{len(y)} median={int(np.median(counts))} max={int(counts.max())} fallback={int(fb.sum())} | {res.stdout.strip()}")
    assert ok == len(y) and fb.sum() == 0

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
tp, cp, fp = out / "fallback.tokens", out / "fallback.counts", out / "fallback.fallback"
res = subprocess.run([str(probe), str(libpath), str(fb_table), str(model), str(hbin),
                      str(tp), str(cp), str(fp)], capture_output=True, text=True, check=True)
toks = np.fromfile(tp, dtype=np.uint32, count=len(y))
fb = np.fromfile(fp, dtype=np.uint8, count=len(y))
ok = int(np.sum(toks == ref))
print(f"ENGINE_GPU fallback match={ok}/{len(y)} fallback={int(fb.sum())}/{len(y)} | {res.stdout.strip()}")
assert ok == len(y) and fb.sum() == len(y)
print("ENGINE_E2E_PASS")
