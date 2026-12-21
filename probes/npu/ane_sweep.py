#!/usr/bin/env python3
# ANE fp16 matmul shape/batch sweep (GAP-ANE-01/02). Uses coremltools to build/compile
# MIL matmul models and a small Swift runner for low-overhead prediction timing.
import os, sys, shutil, subprocess, csv, time
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

TD = "/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode"
WORK = os.path.join(TD, "npu-work")
RUNNER = os.path.join(TD, "ane_run")
PLANNER = os.path.join(TD, "compute_plan")
os.makedirs(WORK, exist_ok=True)

def build(M, K, N, label):
    pkg = os.path.join(WORK, label + ".mlpackage")
    mlc = os.path.join(WORK, label + ".mlmodelc")
    if os.path.isdir(mlc):
        return mlc
    W = (np.random.default_rng(0).standard_normal((K, N)).astype(np.float16) * np.float32(0.01)).astype(np.float16)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, M, K), dtype=types.fp16)])
    def prog(x):
        return mb.matmul(x=x, y=W, name="matmul")
    model = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                       minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    shutil.rmtree(pkg, ignore_errors=True)
    model.save(pkg)
    r = subprocess.run(["xcrun", "coremlcompiler", "compile", pkg, WORK], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return mlc

def plan(mlc, units="all"):
    r = subprocess.run([PLANNER, mlc, units], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if "matmul" in line and line.strip().startswith("op "):
            # op ios18.matmul preferred=ANE supported=[CPU,GPU,ANE] cost=0.700
            parts = line.strip().split()
            pref = [p.split("=")[1] for p in parts if p.startswith("preferred=")][0]
            sup = line.split("supported=[")[1].split("]")[0]
            return pref, sup
    return "?", "?"

def run(mlc, units, runs, warmup=5):
    r = subprocess.run([RUNNER, mlc, units, str(runs), str(warmup)], capture_output=True, text=True)
    load_ms = None; vals = {}
    for line in r.stdout.splitlines():
        if line.startswith("LOAD_MS"):
            load_ms = float(line.split()[1])
        if line.startswith("TIMING"):
            for tok in line.split()[2:]:
                k, v = tok.split("=")
                vals[k] = float(v)
    return load_ms, vals

shapes = []
for M in [1,2,4,8,16,32,64,128,256,512,1024,2304]:
    shapes.append((M,2304,1152))
for M in [1,16,64,128,256,512,1024,2304]:
    shapes.append((M,2304,3072))
for (K,N) in [(2304,2304),(1152,2304),(3072,2304),(2304,128)]:
    for M in [128,512,2304]:
        shapes.append((M,K,N))

out = []
print("M,K,N,units,preferred,supported,load_ms,p50_us,p90_us,p99_us,min_us,mean_us,GFLOPS")
for (M,K,N) in shapes:
    label = f"mm_{M}_{K}_{N}"
    mlc = build(M,K,N,label)
    if not mlc:
        print(f"{M},{K},{N},COMPILE_FAIL")
        continue
    pref_all, sup_all = plan(mlc, "all")
    pref_cpu, _ = plan(mlc, "cpuOnly")
    runs = 300 if M <= 64 else (200 if M <= 256 else (80 if M <= 512 else (40 if M <= 1024 else 20)))
    flops = 2.0 * M * K * N
    for units in ["all","cpuAndNe","cpuOnly"]:
        load_ms, vals = run(mlc, units, runs, 5)
        if not vals:
            print(f"{M},{K},{N},{units},FAIL")
            continue
        gflops = flops / vals["p50"] / 1e3  # flops/us = MFLOPS -> /1e3 = GFLOPS
        print(f"{M},{K},{N},{units},{pref_all},{sup_all},{load_ms:.1f},{vals['p50']:.2f},{vals['p90']:.2f},{vals['p99']:.2f},{vals['min']:.2f},{vals['mean']:.2f},{gflops:.1f}")
