#!/usr/bin/env python3
# ANE empirical limits (GAP-ANE-04): max matmul dims / weight size per program.
import os, shutil, subprocess, time
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
TD="/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode"
WORK=os.path.join(TD,"npu-limits"); os.makedirs(WORK,exist_ok=True)
RUNNER=TD+"/ane_run"; PLANNER=TD+"/compute_plan"
def dir_size(path):
    tot=0
    for root,dirs,files in os.walk(path):
        for f in files:
            try: tot+=os.path.getsize(os.path.join(root,f))
            except OSError: pass
    return tot
def test(M,K,N,label,timeout=90):
    try:
        t0=time.perf_counter()
        W=np.zeros((K,N),dtype=np.float16)
        @mb.program(input_specs=[mb.TensorSpec(shape=(1,M,K), dtype=types.fp16)])
        def prog(x): return mb.matmul(x=x, y=W, name="matmul")
        model=ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
        t_conv=time.perf_counter()-t0
        pkg=os.path.join(WORK,label+".mlpackage"); shutil.rmtree(pkg,ignore_errors=True); model.save(pkg)
        t0=time.perf_counter()
        try:
            r=subprocess.run(["xcrun","coremlcompiler","compile",pkg,WORK],capture_output=True,text=True,timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"{label} M={M} K={K} N={N} weight_MB={K*N*2/1e6:.1f} COMPILE_TIMEOUT>{timeout}s"); return
        t_comp=time.perf_counter()-t0
        if r.returncode!=0:
            print(f"{label} M={M} K={K} N={N} weight_MB={K*N*2/1e6:.1f} COMPILE_FAIL {r.stderr.strip()[:160]}"); return
        mlc=os.path.join(WORK,label+".mlmodelc")
        sz=dir_size(mlc)
        rr=subprocess.run([RUNNER,mlc,"all","10","2"],capture_output=True,text=True,timeout=timeout)
        load=[float(l.split()[1]) for l in rr.stdout.splitlines() if l.startswith("LOAD_MS")]
        timing=[l for l in rr.stdout.splitlines() if l.startswith("TIMING")]
        print(f"{label} M={M} K={K} N={N} weight_MB={K*N*2/1e6:.1f} conv_ms={t_conv*1000:.0f} comp_ms={t_comp*1000:.0f} mlmodelc_MB={sz/1e6:.1f} load_ms={load[0] if load else None} {timing[0] if timing else rr.stdout.strip()[:100]}")
        shutil.rmtree(mlc,ignore_errors=True); shutil.rmtree(pkg,ignore_errors=True)
    except Exception as e:
        print(f"{label} M={M} K={K} N={N} FAIL {type(e).__name__}: {str(e)[:160]}")
for N in [1152,4096,8192,16384,32768,65536]:
    test(128,2304,N,f"N{N}")
for K in [8192,16384,32768,65536]:
    test(128,K,64,f"K{K}")
