# adversarial verifier 1: recompute AttnRes mixes at the drafter taps (mixed-vs-partial claims)
import json, struct, numpy as np
RUNS='/Users/umang/.claude/jobs/4e80c85d/tmp/runs'
CK='/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
f=open(CK,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
def W(k):
    m=H[k]; a,b=m['data_offsets']
    if m['dtype']=='BF16': return (np.memmap(CK,np.uint16,'r',base+a,(b-a)//2).astype(np.uint32)<<16).view(np.float32).reshape(m['shape'])
    return np.memmap(CK,np.float32,'r',base+a,(b-a)//4).reshape(m['shape'])
TAGS=['t1_prose64','t2_code64','t3_chat64','t4_num64','t5_rep64','t6_test16bos']
rstd=lambda x:1/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)
def mixw(src,q):
    x=np.stack(src); r=rstd(x); lg=(x@(q/np.sqrt(q.size)))[...,None]*r; e=np.exp(lg-lg.max(0)); w=e/e.sum(0)
    return (w*r*x).sum(0), w[...,0]   # mix [T,H], weights [S,T]
cos=lambda a,b:(a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
rms=lambda a:np.sqrt((a*a).mean(-1))
out={}
for t in TAGS:
    z=np.load(f'{RUNS}/{t}.npz'); g=lambda k:z[k][1:].astype(np.float32)
    x0=g('00.partial_in'); B1=g('05.partial_out')
    cfg={5:(5,[x0],g('05.partial_in')), 23:(11,[x0,B1],g('23.partial_in')), 41:(17,[x0,B1,g('35.partial_out')],g('41.partial_in')),
         47:(23,[x0,B1,g('35.partial_out'),g('41.partial_out')],g('47.partial_in'))}
    o={}
    for v,(l,blocks,P) in cfg.items():
        Q=W(f'model.llm.attn_res.attn_queries.{l-1}'); Q=np.atleast_2d(Q)
        d={'nq':Q.shape[0],'rms_partial':round(float(np.median(rms(P))),2)}
        for si,name in enumerate('qkv'[:Q.shape[0]]):
            m,w=mixw(blocks+[P],Q[si])
            d[name]=dict(w=[round(float(np.median(x)),3) for x in w], cos_partial=round(float(np.median(cos(m,P))),3),
                         cos_x0=round(float(np.median(cos(m,x0))),3), rms=round(float(np.median(rms(m))),2),
                         rel_vs_trace=round(float(np.linalg.norm(m-g(f'{v:02}.in_{name}'))/np.linalg.norm(m)),3),
                         cos_trace=round(float(np.median(cos(m,g(f'{v:02}.in_{name}')))),3))
        o[v]=d
    out[t]=o
print(json.dumps(out))
