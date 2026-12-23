# Where does the rounding error of a BF16 merge go? CPU only.
import sys,numpy as np,importlib.util
src=open(sys.argv[1]).read().split("B=ST(base)")[0].replace("lib=c.CDLL(sys.argv[1]).pack_lossless","").replace("lib.argtypes=[c.c_void_p,c.c_uint,c.c_uint,c.c_void_p,c.c_void_p]","")
exec(src)
B=ST(base); rng=np.random.default_rng(0)
for a in ['opencode','pi','codex']:
    L=ST(root+a+'/adapter_model.safetensors')
    for m in ['wq_du','wk_dv','wv_dv','wo_ud']:
        dd=ed=ee=ie=0.0
        for l in range(24):
            p='base_model.model.model.llm.layers.%d.attn.%s.lora_'%(l,m)
            A=L.get(p+'A.weight').astype(np.float64); Bm=L.get(p+'B.weight').astype(np.float64)
            W=wid(B.get('model.llm.layers.%d.attn.%s.weight'%(l,m),True))
            D=(2.0*(Bm@A)).astype(np.float32); E=wid(bfb(W+D))-W; N=(E-D).astype(np.float64)
            Q,_=np.linalg.qr(A.T)
            dd+=(D.astype(np.float64)**2).sum(); ed+=(E.astype(np.float64)*D).sum(); ee+=(N**2).sum(); ie+=((N@Q)**2).sum()
        print('%s %s kept gain <E,D>/<D,D> %.4f | error, any input %.4f | error, inputs in the span of A %.4f'%(a,m,ed/dd,(ee/dd)**.5,(ie/dd)**.5),flush=True)
