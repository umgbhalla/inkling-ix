#!/usr/bin/env python3
# ANE compile time and load/cache behaviour (GAP-ANE-08).
import os, shutil, subprocess, time, glob
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
TD="/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode"
WORK=os.path.join(TD,"npu-compile"); os.makedirs(WORK,exist_ok=True)
RUNNER=TD+"/ane_run"; PLANNER=TD+"/compute_plan"
def dir_size(path):
    if not os.path.exists(path): return 0
    tot=0
    for root,dirs,files in os.walk(path):
        for f in files:
            try: tot+=os.path.getsize(os.path.join(root,f))
            except OSError: pass
    return tot
cache=os.path.expanduser("~/Library/Caches/com.apple.e5rt.e5bundlecache")
cache2=os.path.expanduser("~/Library/Caches/com.apple.CoreML")
print("cache_before e5rt_bytes=",dir_size(cache),"CoreML_bytes=",dir_size(cache2))
for L in [1,6,24]:
    rng=np.random.default_rng(0)
    W1=(rng.standard_normal((2304,1152)).astype(np.float16)*np.float32(0.01)).astype(np.float16)
    W2=(rng.standard_normal((1152,1152)).astype(np.float16)*np.float32(0.01)).astype(np.float16)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,128,2304), dtype=types.fp16)])
    def prog(x):
        y=mb.matmul(x=x, y=W1, name="mm0")
        for i in range(1, L):
            y=mb.matmul(x=y, y=W2, name=f"mm{i}")
        return y
    t0=time.perf_counter()
    model=ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    t_conv=time.perf_counter()-t0
    pkg=os.path.join(WORK,f"chain{L}.mlpackage"); shutil.rmtree(pkg,ignore_errors=True); model.save(pkg)
    t0=time.perf_counter()
    r=subprocess.run(["xcrun","coremlcompiler","compile",pkg,WORK],capture_output=True,text=True)
    t_comp=time.perf_counter()-t0
    if r.returncode!=0:
        print(f"L={L} COMPILE_FAIL {r.stderr[:200]}"); continue
    mlc=os.path.join(WORK,f"chain{L}.mlmodelc")
    sz=dir_size(mlc)
    # cold/warm load in separate processes (ane_run prints LOAD_MS)
    loads=[]
    for rep in range(2):
        rr=subprocess.run([RUNNER,mlc,"all","20","3"],capture_output=True,text=True)
        lm=[float(l.split()[1]) for l in rr.stdout.splitlines() if l.startswith("LOAD_MS")]
        tl=[l for l in rr.stdout.splitlines() if l.startswith("TIMING")]
        loads.append((lm[0] if lm else None, tl[0] if tl else ""))
    print(f"L={L} convert_ms={t_conv*1000:.0f} coremlcompiler_ms={t_comp*1000:.0f} mlmodelc_bytes={sz} load1_ms={loads[0][0]} load2_ms={loads[1][0]} {loads[1][1]}")
print("cache_after e5rt_bytes=",dir_size(cache),"CoreML_bytes=",dir_size(cache2))
