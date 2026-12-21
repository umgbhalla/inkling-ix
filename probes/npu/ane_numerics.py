#!/usr/bin/env python3
# ANE matmul numerics probe (GAP-ANE-06): accumulation precision and rounding.
import os, sys, shutil, subprocess
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

TD = "/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode"
WORK = os.path.join(TD, "npu-num"); os.makedirs(WORK, exist_ok=True)
RUNNER = os.path.join(TD, "ane_run"); PLANNER = os.path.join(TD, "compute_plan")

def build(M,K,N,W,label):
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,M,K), dtype=types.fp16)])
    def prog(x):
        return mb.matmul(x=x, y=W, name="matmul")
    model = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                       minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    pkg = os.path.join(WORK,label+".mlpackage"); shutil.rmtree(pkg, ignore_errors=True); model.save(pkg)
    r = subprocess.run(["xcrun","coremlcompiler","compile",pkg,WORK],capture_output=True,text=True)
    if r.returncode != 0: raise RuntimeError(r.stderr[:200])
    return os.path.join(WORK,label+".mlmodelc")

def run(mlc, units, x, runs=5):
    xb = os.path.join(WORK,"x.bin"); x.astype(np.float32).tofile(xb)
    ob = os.path.join(WORK,f"out_{units}.bin")
    r = subprocess.run([RUNNER, mlc, units, str(runs), "1", xb, ob], capture_output=True, text=True)
    if not os.path.exists(ob): raise RuntimeError(r.stdout + r.stderr)
    return np.fromfile(ob, dtype=np.float32)

M,K,N = 128, 2304, 128
rng = np.random.default_rng(42)
# Case A: accumulation precision. x = all ones; column 0 has 2048 at k=0, 1.0 for rest.
W = np.zeros((K,N), dtype=np.float16)
W[:,0] = 1.0; W[0,0] = 2048.0
# other columns random small
W[:,1:] = (rng.standard_normal((K,N-1))*0.1).astype(np.float16)
x = np.ones((1,M,K), dtype=np.float16)
mlc = build(M,K,N,W,"acc")
for units in ["all","cpuAndNe","cpuOnly"]:
    out = run(mlc, units, x)
    col0 = out.reshape(M,N)[:,0]
    print(f"ACC units={units} col0[0]={col0[0]} bits={col0[0].view(np.uint32):#x} unique={np.unique(col0)[:5]}")
ref32 = (x.reshape(M,K).astype(np.float32) @ W.astype(np.float32).reshape(K,N))
print("ref fp32 col0[0]=", ref32[0,0], "-> fp16", np.float16(ref32[0,0]))
# Case B: rounding mode. x row = 1.0; W column values chosen so products sum to halfway values.
# Use random vectors and compare bit-exactness between ALL and CPU_ONLY and references.
x2 = (rng.standard_normal((1,M,K))*0.5).astype(np.float16)
out_all = run(mlc,"all",x2); out_cpu = run(mlc,"cpuOnly",x2)
r32 = x2.reshape(M,K).astype(np.float32) @ W.astype(np.float32).reshape(K,N)
print("RANDOM max_abs_diff(ALL,CPU_ONLY)=", float(np.max(np.abs(out_all-out_cpu))))
print("RANDOM max_abs_err(ALL,fp32ref)=", float(np.max(np.abs(out_all.reshape(M,N)-r32))))
print("RANDOM max_abs_err(CPU_ONLY,fp32ref)=", float(np.max(np.abs(out_cpu.reshape(M,N)-r32))))
# Bit comparison of fp16-rounded fp32 ref vs outputs
ref16 = np.float16(r32).astype(np.float32)
print("RANDOM exact_bits(ALL==fp16(fp32ref))=", int(np.sum(out_all.reshape(M,N).astype(np.float16).view(np.uint16)==ref16.astype(np.float16).view(np.uint16))), "/", M*N)
print("RANDOM exact_bits(CPU_ONLY==fp16(fp32ref))=", int(np.sum(out_cpu.reshape(M,N).astype(np.float16).view(np.uint16)==ref16.astype(np.float16).view(np.uint16))), "/", M*N)
# Case C: small K=64 to see precision of dot product with cancellation
K3,N3 = 64,128
W3 = (rng.standard_normal((K3,N3))*0.5).astype(np.float16)
x3 = (rng.standard_normal((1,M,K3))*0.5).astype(np.float16)
mlc3 = build(M,K3,N3,W3,"smallk")
for units in ["all","cpuOnly"]:
    o = run(mlc3,units,x3)
    r3 = x3.reshape(M,K3).astype(np.float32) @ W3.astype(np.float32).reshape(K3,N3)
    o16 = o.reshape(M,N3).astype(np.float16); r16 = r3.astype(np.float16)
    bits = int(np.sum(o16.view(np.uint16)==r16.view(np.uint16)))
    print(f"SMALLK units={units} max_abs_err={float(np.max(np.abs(o.reshape(M,N3)-r3))):.6g} exact_fp16_bits={bits}/{M*N3}")
