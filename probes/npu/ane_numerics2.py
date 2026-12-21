#!/usr/bin/env python3
# Refined ANE matmul numerics: accumulation precision/order and rounding mode.
import os, shutil, subprocess
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
TD="/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode"
WORK=os.path.join(TD,"npu-num2"); os.makedirs(WORK,exist_ok=True)
RUNNER=TD+"/ane_run"
def build(M,K,N,W,label):
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,M,K), dtype=types.fp16)])
    def prog(x): return mb.matmul(x=x, y=W, name="matmul")
    model=ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    pkg=os.path.join(WORK,label+".mlpackage"); shutil.rmtree(pkg,ignore_errors=True); model.save(pkg)
    r=subprocess.run(["xcrun","coremlcompiler","compile",pkg,WORK],capture_output=True,text=True)
    if r.returncode!=0: raise RuntimeError(r.stderr[:200])
    return os.path.join(WORK,label+".mlmodelc")
def run(mlc,units,x):
    xb=os.path.join(WORK,"x.bin"); x.astype(np.float32).tofile(xb)
    ob=os.path.join(WORK,f"out_{units}.bin")
    if os.path.exists(ob): os.remove(ob)
    r=subprocess.run([RUNNER,mlc,units,"3","1",xb,ob],capture_output=True,text=True)
    return np.fromfile(ob,dtype=np.float32)
# chunk-size test with K variants
for K in [512,1024,1152,1536,2048,2304,3072,4608]:
    M,N=128,32
    W=np.ones((K,N),dtype=np.float16); W[0,0]=np.float16(2048.0); W[1:,0]=1.0
    # only column 0 informative, others zero
    W[:,1:]=0
    mlc=build(M,K,N,W,f"chunk{K}")
    o=run(mlc,"all",np.ones((1,M,K),dtype=np.float16)).reshape(M,N)[:,0]
    # candidate fp16 accumulations for column 0
    col=W[:,0]
    def seq(a):
        s=np.float16(0)
        for v in a: s=np.float16(s+v)
        return s
    def tree(a):
        a=a.copy()
        while len(a)>1:
            if len(a)%2: a=np.append(a,np.float16(0))
            a=np.float16(a[0::2]+a[1::2])
        return a[0]
    def chunks(a,c):
        tot=np.float16(0)
        for i in range(0,len(a),c):
            tot=np.float16(tot+seq(a[i:i+c]))
        return tot
    print(f"K={K} model={o[0]:.1f} unique={np.unique(o)[:3]} seq_fp16={float(seq(col)):.1f} tree_fp16={float(tree(col)):.1f} fp32={float(np.sum(col.astype(np.float32))):.1f} chunk1152={float(chunks(col,1152)):.1f}")
# random comparison with candidate fp16 accumulation orders
M,K,N=128,2304,128
rng=np.random.default_rng(7)
W=(rng.standard_normal((K,N))*0.1).astype(np.float16)
x=(rng.standard_normal((1,M,K))*0.5).astype(np.float16)
mlc=build(M,K,N,W,"rand")
out_all=run(mlc,"all",x).reshape(M,N)
out_cpu=run(mlc,"cpuOnly",x).reshape(M,N)
print("random ALL==CPU_ONLY exact:", int(np.sum(out_all.astype(np.float16).view(np.uint16)==out_cpu.astype(np.float16).view(np.uint16))), "/", M*N)
# compare against references (fp16 output)
xr=x.reshape(M,K).astype(np.float32); Wf=W.astype(np.float32)
ref32=(xr@Wf).astype(np.float16)
ref16seq=np.empty((M,N),dtype=np.float16)
# vectorized fp16 sequential across K (slow but 128*128*2304 ~ 38M ops; do first 8 rows)
for i in range(8):
    for j in range(N):
        s=np.float16(0)
        for k in range(K): s=np.float16(s+np.float16(xr[i,k]*Wf[k,j]))
        ref16seq[i,j]=s
print("first8 rows exact vs fp32ref:", int(np.sum(out_all[:8].astype(np.float16).view(np.uint16)==ref32[:8].view(np.uint16))), "/", 8*N)
print("first8 rows exact vs fp16seq:", int(np.sum(out_all[:8].astype(np.float16).view(np.uint16)==ref16seq.view(np.uint16))), "/", 8*N)
print("max abs err vs fp32ref:", float(np.max(np.abs(out_all-ref32.astype(np.float32)))))
print("max rel err vs fp32ref:", float(np.max(np.abs(out_all-ref32.astype(np.float32))/(np.abs(ref32.astype(np.float32))+1e-6))))
