#!/usr/bin/env python3
# Light Core ML / ANE exploration probe (GAP-ANE-01/02/03/04/08).
# Builds tiny MIL matmul programs, compiles with coremltools, runs on the
# available compute units, and reports timing. No long sweeps.
import os, sys, time, json, tempfile, shutil
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

OUT = os.environ.get("ANE_OUT", "probes/results/private/ANE.raw.txt")
lines = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)

log("coremltools", ct.__version__, "numpy", np.__version__)
log("platform", sys.platform, sys.version)

def make_matmul_model(M, K, N, dtype=np.float16, name="mm"):
    # weight stored as const in the MIL graph
    W = (np.random.default_rng(0).standard_normal((K, N)).astype(dtype) * np.float32(0.01)).astype(dtype)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, M, K), dtype=types.fp16)])
    def prog(x):
        return mb.matmul(x=x, y=W, name="matmul")
    model = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )
    return model

def run_model(model, x, compute_units, label, runs=20, warmup=3):
    path = os.path.join(TMP, f"{label}.mlpackage")
    if os.path.exists(path): shutil.rmtree(path)
    model.save(path)
    t0 = time.perf_counter()
    m = ct.models.MLModel(path, compute_units=compute_units)
    load_s = time.perf_counter() - t0
    # warmup
    for _ in range(warmup):
        y = m.predict({"x": x})
    out = y[list(y.keys())[0]]
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        y = m.predict({"x": x})
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    # check output
    return m, out, load_s, ts

TMP = tempfile.mkdtemp(prefix="ix-ane-", dir="/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode")
log("tmp", TMP)

# 1) tiny 64x64x64 matmul to verify pipeline and compare compute units
for cu_name, cu in [("ALL", ct.ComputeUnit.ALL), ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE), ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY), ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU)]:
    try:
        model = make_matmul_model(64, 64, 64, name="tiny")
        x = np.random.default_rng(1).standard_normal((1, 64, 64)).astype(np.float16)
        m, out, load_s, ts = run_model(model, x, cu, f"tiny_{cu_name}", runs=10, warmup=2)
        log(f"tiny64 {cu_name}: load={load_s*1000:.1f}ms p50={np.percentile(ts,50)*1000:.3f}ms p99={np.percentile(ts,99)*1000:.3f}ms out_shape={out.shape} out_dtype={out.dtype} out0={float(out.flatten()[0]):.5f}")
    except Exception as e:
        log(f"tiny64 {cu_name}: FAIL {type(e).__name__}: {e}")

# 2) layer-like matmuls: x is (B, M, K), weight (K, N)
cases = [
    ("1x2304x1152_to_1152", 1, 2304, 1152, 1152),
    ("1x2304x3072_to_3072", 1, 2304, 3072, 3072),
    ("1x1x2304_to_1152", 1, 1, 2304, 1152),
    ("1x1x2304_to_3072", 1, 1, 2304, 3072),
]
for label, B, M, K, N in cases:
    try:
        model = make_matmul_model(M, K, N, name=label)
        x = np.random.default_rng(2).standard_normal((B, M, K)).astype(np.float16)
        for cu_name, cu in [("ALL", ct.ComputeUnit.ALL), ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE), ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY)]:
            runs = 20 if M >= 2304 else 50
            m, out, load_s, ts = run_model(model, x, cu, f"{label}_{cu_name}", runs=runs, warmup=3)
            log(f"{label} {cu_name}: load={load_s*1000:.1f}ms p50={np.percentile(ts,50)*1000:.3f}ms p99={np.percentile(ts,99)*1000:.3f}ms min={np.min(ts)*1000:.3f}ms")
    except Exception as e:
        log(f"{label}: FAIL {type(e).__name__}: {e}")

# 3) inspect spec / compute unit metadata if available
try:
    model = make_matmul_model(64, 64, 64, name="meta")
    spec = model.get_spec()
    log("spec keys", [f.name for f,_ in spec.ListFields()])
    log("spec description summary", spec.description.summary[:200] if spec.description.HasField("summary") else "(no summary)")
except Exception as e:
    log("meta FAIL", type(e).__name__, e)

open(OUT, "w").write("\n".join(lines) + "\n")
log("wrote", OUT)
