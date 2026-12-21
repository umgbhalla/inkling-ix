#!/usr/bin/env python3
# ANE resident-program probe (GAP-ANE-04): load N compiled models and evaluate each.
import os, time, resource, subprocess
import numpy as np, coremltools as ct
TD="/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode"
mlc=os.path.join(TD,"npu-work","mm_128_2304_1152.mlmodelc")
if not os.path.isdir(mlc):
    print("missing", mlc); raise SystemExit(1)
x=np.random.default_rng(0).standard_normal((1,128,2304)).astype(np.float16)
models=[]
def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
print("rss_start_mb", round(rss_mb(),1))
for n in [1,2,4,8,16,24,32]:
    t0=time.perf_counter()
    while len(models)<n:
        try:
            models.append(ct.models.MLModel(mlc, compute_units=ct.ComputeUnit.ALL))
        except Exception as e:
            print("load_fail_at",len(models),type(e).__name__,str(e)[:120]); break
    dt=time.perf_counter()-t0
    ok=0
    for m in models:
        try:
            m.predict({"x": x}); ok+=1
        except Exception as e:
            print("predict_fail", ok, str(e)[:80]); break
    print(f"resident={len(models)} loaded_ok_predict={ok}/{len(models)} load_step_s={dt:.2f} rss_mb={rss_mb():.1f}")
    if len(models)<n: break
