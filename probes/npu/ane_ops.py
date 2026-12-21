#!/usr/bin/env python3
# Core ML op x dtype routing/support matrix probe (GAP-ANE-03).
# Builds tiny MIL graphs per op, compiles, and reads MLComputePlan preferred/supported devices.
import os, sys, shutil, subprocess, json
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

TD = "/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode"
WORK = os.path.join(TD, "npu-ops")
PLANNER = os.path.join(TD, "compute_plan")
os.makedirs(WORK, exist_ok=True)

def convert_and_plan(name, builder, shape=(1,128,2304), dtype=types.fp16):
    try:
        @mb.program(input_specs=[mb.TensorSpec(shape=shape, dtype=dtype)])
        def prog(x):
            return builder(x)
        model = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                           minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    except Exception as e:
        return f"{name}: CONVERT_FAIL {type(e).__name__}: {str(e)[:180]}"
    pkg = os.path.join(WORK, name + ".mlpackage")
    shutil.rmtree(pkg, ignore_errors=True)
    model.save(pkg)
    r = subprocess.run(["xcrun", "coremlcompiler", "compile", pkg, WORK], capture_output=True, text=True)
    if r.returncode != 0:
        return f"{name}: COMPILE_FAIL {r.stderr.strip()[:180]}"
    mlc = os.path.join(WORK, name + ".mlmodelc")
    out = {}
    for units in ["all", "cpuAndNe", "cpuOnly"]:
        rr = subprocess.run([PLANNER, mlc, units], capture_output=True, text=True)
        ops = []
        for line in rr.stdout.splitlines():
            if line.strip().startswith("op "):
                parts = line.strip().split()
                opname = parts[1]
                pref = [p.split("=")[1] for p in parts if p.startswith("preferred=")][0]
                sup = line.split("supported=[")[1].split("]")[0]
                cost = [p.split("=")[1] for p in parts if p.startswith("cost=")][0]
                if opname != "const":
                    ops.append(f"{opname}:pref={pref},sup=[{sup}],cost={cost}")
        out[units] = " ; ".join(ops)
    return f"{name}: ALL {out['all']} || CPU_NE {out['cpuAndNe']} || CPU {out['cpuOnly']}"

rng = np.random.default_rng(0)
def rnd(*shape): return (rng.standard_normal(shape).astype(np.float16) * 0.1).astype(np.float16)
tests = {
 "matmul": lambda x: mb.matmul(x=x, y=rnd(2304,1152), name="mm"),
 "linear": lambda x: mb.linear(x=x, weight=rnd(1152,2304), bias=np.zeros(1152,dtype=np.float16)),
 "softmax": lambda x: mb.softmax(x=x, axis=-1),
 "layer_norm": lambda x: mb.layer_norm(x=x, axes=[-1], gamma=np.ones(2304,dtype=np.float16), beta=np.zeros(2304,dtype=np.float16)),
 "rms_norm_manual": lambda x: mb.mul(x=mb.mul(x=x, y=mb.rsqrt(x=mb.add(x=mb.reduce_mean(x=mb.square(x=x), axes=[-1], keep_dims=True), y=np.float16(1e-5)))), y=np.ones(2304,dtype=np.float16)),
 "tanh": lambda x: mb.tanh(x=x),
 "sigmoid": lambda x: mb.sigmoid(x=x),
 "silu": lambda x: mb.silu(x=x),
 "gelu": lambda x: mb.gelu(x=x),
 "exp": lambda x: mb.exp(x=x),
 "log": lambda x: mb.log(x=mb.add(x=mb.abs(x=x), y=np.float16(1e-3))),
 "sqrt": lambda x: mb.sqrt(x=mb.abs(x=x)),
 "rsqrt": lambda x: mb.rsqrt(x=mb.add(x=mb.abs(x=x), y=np.float16(1e-3))),
 "pow2": lambda x: mb.pow(x=x, y=np.float16(2.0)),
 "relu": lambda x: mb.relu(x=x),
 "add": lambda x: mb.add(x=x, y=x),
 "mul": lambda x: mb.mul(x=x, y=x),
 "div": lambda x: mb.real_div(x=x, y=mb.add(x=mb.abs(x=x), y=np.float16(1.0))),
 "maximum": lambda x: mb.maximum(x=x, y=x),
 "clip": lambda x: mb.clip(x=x, alpha=-1.0, beta=1.0),
 "reduce_sum": lambda x: mb.reduce_sum(x=x, axes=[-1], keep_dims=True),
 "reduce_max": lambda x: mb.reduce_max(x=x, axes=[-1], keep_dims=True),
 "reduce_mean": lambda x: mb.reduce_mean(x=x, axes=[-1], keep_dims=True),
 "reduce_l2": lambda x: mb.reduce_l2_norm(x=x, axes=[-1], keep_dims=True),
 "argmax": lambda x: mb.reduce_argmax(x=x, axis=-1, keep_dims=True),
 "topk": lambda x: mb.topk(x=x, k=8, axis=-1),
 "gather": lambda x: mb.gather(x=x, indices=np.arange(0,128,dtype=np.int32).reshape(1,128), axis=1, validate_indices=False),
 "concat": lambda x: mb.concat(values=[x,x], axis=-1),
 "reshape": lambda x: mb.reshape(x=x, shape=[1,64,4608]),
 "transpose": lambda x: mb.transpose(x=x, perm=[0,2,1]),
 "slice": lambda x: mb.slice_by_index(x=x, begin=[0,0,0], end=[1,64,2304]),
 "pad": lambda x: mb.pad(x=x, pad=[0,0,0,0,0,0,8,8], mode="constant", constant_val=np.float16(0.0)),
 "tile": lambda x: mb.tile(x=x, reps=[1,1,2]),
 "cast_fp32": lambda x: mb.cast(x=x, dtype="fp32"),
 "select": lambda x: mb.select(cond=mb.greater(x=x, y=np.float16(0.0)), a=x, b=mb.mul(x=x, y=np.float16(-1.0))),
 "scaled_dot_product_attention": lambda x: mb.scaled_dot_product_attention(query=mb.reshape(x=x, shape=[1,24,128,96]), key=mb.reshape(x=x, shape=[1,8,128,96]), value=mb.reshape(x=x, shape=[1,8,128,96])),
 "conv": lambda x: mb.conv(x=mb.reshape(x=x, shape=[1,1,128,2304]), weight=rnd(32,1,3,3), strides=[1,1], pad_type="same"),
 "avg_pool": lambda x: mb.avg_pool(x=mb.reshape(x=x, shape=[1,1,128,2304]), kernel_sizes=[3,3], strides=[1,1], pad_type="valid"),
 "instance_norm": lambda x: mb.instance_norm(x=x),
 "l2_norm": lambda x: mb.l2_norm(x=x),
 "cumsum": lambda x: mb.cumsum(x=x, axis=-1),
}
print("op | result")
for name, fn in tests.items():
    print(convert_and_plan(name, fn))
