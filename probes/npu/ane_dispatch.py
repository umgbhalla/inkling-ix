#!/usr/bin/env python3
# ANE dispatch latency probe (GAP-ANE-02): smallest ANE-preferred graphs + p50/p99.
import os, shutil, subprocess
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
TD="/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode"
WORK=os.path.join(TD,"npu-disp"); os.makedirs(WORK,exist_ok=True)
RUNNER=TD+"/ane_run"; PLANNER=TD+"/compute_plan"
def build(label, shape, fn):
    @mb.program(input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp16)])
    def prog(x): return fn(x)
    model=ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    pkg=os.path.join(WORK,label+".mlpackage"); shutil.rmtree(pkg,ignore_errors=True); model.save(pkg)
    r=subprocess.run(["xcrun","coremlcompiler","compile",pkg,WORK],capture_output=True,text=True)
    if r.returncode!=0: return None
    return os.path.join(WORK,label+".mlmodelc")
def plan(mlc):
    r=subprocess.run([PLANNER,mlc,"all"],capture_output=True,text=True)
    pref=[]
    for line in r.stdout.splitlines():
        if line.strip().startswith("op "):
            parts=line.strip().split(); op=parts[1]
            if op=="const": continue
            p=[x.split("=")[1] for x in parts if x.startswith("preferred=")][0]
            sup=line.split("supported=[")[1].split("]")[0]
            pref.append(f"{op}:{p}[{sup}]")
    return " ".join(pref)
def run(mlc,units,runs=2000):
    r=subprocess.run([RUNNER,mlc,units,str(runs),"50"],capture_output=True,text=True)
    for l in r.stdout.splitlines():
        if l.startswith("TIMING") or l.startswith("LOAD_MS"): print("  ",l)
# small matmul routing search
for K,N in [(256,256),(512,512),(1024,256),(2304,256),(2304,512),(2304,1024),(1152,1152)]:
    label=f"mm128_{K}_{N}"
    W=np.zeros((K,N),dtype=np.float16)
    mlc=build(label,(1,128,K),lambda x,W=W: mb.matmul(x=x,y=W,name="matmul"))
    if mlc: print(f"{label}: {plan(mlc)}")
# tiny op graphs
for label,shape,fn in [
    ("identity", (1,128,2304), lambda x: mb.identity(x=x)),
    ("transpose", (1,128,2304), lambda x: mb.transpose(x=x,perm=[0,2,1])),
    ("conv_small", (1,1,128,2304), lambda x: mb.conv(x=x, weight=np.zeros((8,1,3,3),dtype=np.float16), strides=[1,1], pad_type="same")),
    ("conv_tiny", (1,1,16,16), lambda x: mb.conv(x=x, weight=np.zeros((8,1,3,3),dtype=np.float16), strides=[1,1], pad_type="same")),
]:
    mlc=build(label,shape,fn)
    if not mlc:
        print(label,"COMPILE_FAIL"); continue
    print(f"{label}: {plan(mlc)}")
    run(mlc,"all",2000)
