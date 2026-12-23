import sys,time,json,numpy as np,resource,importlib.util
sys.path.insert(0,"/path/to/inkling-ix/ref")
from ixref import model,ops,formats
s=importlib.util.spec_from_file_location("r","/path/to/adapters/out/exp-quantized-run.py"); r=importlib.util.module_from_spec(s); s.loader.exec_module(r)
P="/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"; F=np.float32; bf=formats.bf
ad=r.xq.ST(r.xq.HF/"opencode"/"adapter_model.safetensors")
class W(formats.Weights):
    def __init__(s,how): super().__init__(P); s.map.close(); s.how=how
    def raw(s,n):  # fresh mapping per tensor: resident memory stays small
        t=s.header[n]; a,b=t["data_offsets"]; return np.memmap(P,s.DTYPES[t["dtype"]],"r",s.base+a,tuple(t["shape"]))
    def __call__(s,n):
        w=super().__call__(n); w=np.asarray(w); p=n.split(".")
        if len(p)==7 and p[4]=="attn" and p[5] in r.xq.PROJ: return M(w,s.how,*r.xq.factors(ad,int(p[3]),p[5]))
        return w
class M:
    __array_ufunc__=None
    def __init__(s,w,h,A,B): s.w,s.h,s.A,s.B=w,h,A,B
    T=property(lambda s:s)
    def __rmatmul__(s,x):
        h=s.h; w=s.w
        if h=="base": return x@w.T
        if h=="base64": return (x.astype(np.float64)@w.T.astype(np.float64)).astype(F)
        d=2*(s.B@s.A)
        if h=="exact": return x@(w+d).T
        if h=="bf16": return x@bf(w+d).T
        if h=="sep": return x@w.T+2*((x@s.A.T)@s.B.T)
        if h=="sepround": return bf(x@w.T)+bf(2*(bf(x@s.A.T)@s.B.T))
ids=r.tokens(); out=sys.argv[1]
for h in sys.argv[2:]:
    t=time.time(); m=model.Model.__new__(model.Model); m.log,m.trace,m.at=(lambda*_:None),None,-1; m.w=W(h)
    L=m.logits(m.hidden(ids)).astype(np.float64); L-=np.logaddexp.reduce(L,-1)[:,None]; np.save(f"{out}/cq-{h}.npy",L.astype(F)); print(h,len(ids),round(time.time()-t),"s maxrss",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,flush=True)
