# Re-check of the fold table on all 96 matrices, six adapters, scales 1.0 and 1.25. CPU only, weights only.
import json,struct,sys,numpy as np,ml_dtypes
B="/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"; H="/path/to/adapters/hf/"
def hdr(p):
    with open(p,"rb") as f: n=struct.unpack("<Q",f.read(8))[0]; return p,json.loads(f.read(n)),8+n
def rd(s,k):
    p,h,o=s; t=h[k]; a,b=t["data_offsets"]
    with open(p,"rb") as f: f.seek(o+a); d=f.read(b-a)
    return np.frombuffer(d,{"F32":np.float32,"BF16":ml_dtypes.bfloat16}[t["dtype"]]).reshape(t["shape"]).astype(np.float32)
base=hdr(B); rng=np.random.default_rng(1); R={}
for a in ["pi","opencode","hermes","codex","omp","dsh"]:
    s=hdr(H+a+"/adapter_model.safetensors")
    for l in range(24):
        for m in ["wq_du","wk_dv","wv_dv","wo_ud"]:
            n=f"model.llm.layers.{l}.attn.{m}"; W=rd(base,n+".weight"); A=rd(s,"base_model.model."+n+".lora_A.weight"); D=2*(rd(s,"base_model.model."+n+".lora_B.weight")@A)
            X=A.T@rng.standard_normal((32,64),np.float32); Y=D@X; dd=np.vdot(D,D)
            for c in (1.0,1.25):
                E=(W+np.float32(c)*D).astype(ml_dtypes.bfloat16).astype(np.float32)-W
                R.setdefault((a,c),[]).append((np.vdot(E,D)/dd,np.linalg.norm(E-D)/np.sqrt(dd),np.linalg.norm(E@X-Y)/np.linalg.norm(Y)))
    for c in (1.0,1.25):
        v=np.array(R[a,c]); print(a,c,len(v),"median kept,err,err on read inputs",np.round(np.median(v,0),3),"kept range",v[:,0].min().round(2),v[:,0].max().round(2),flush=True)
