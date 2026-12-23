
import json,struct,sys,numpy as np
root='/path/to/adapters/hf/'
bp='/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
def op(p):
    f=open(p,'rb');n=struct.unpack('<Q',f.read(8))[0];return f,json.loads(f.read(n)),8+n
def raw(s,k):
    f,h,o=s;t=h[k];a,b=t['data_offsets'];f.seek(o+a);return f.read(b-a),t
def f32(s,k):
    d,t=raw(s,k)
    if t['dtype']=='F32':return np.frombuffer(d,'<f4').reshape(t['shape'])
    assert t['dtype']=='BF16',t; z=np.zeros((len(d)//2,2),'<u2');z[:,1]=np.frombuffer(d,'<u2');return z.view('<f4').reshape(t['shape'])
def rb(x): # nearest even bf16 by neighbours in float64
    x=np.asarray(x,np.float32);u=x.view(np.uint32);lo=u&np.uint32(0xffff0000);hi=lo+np.uint32(0x10000)
    L=lo.view(np.float32);H=hi.view(np.float32);x6=x.astype(np.float64)
    dl=np.abs(x6-L);dh=np.abs(H.astype(np.float64)-x6);odd=((lo>>np.uint32(16))&np.uint32(1)).astype(bool)
    return np.where((dh<dl)|((dh==dl)&odd),H,L)
b=op(bp)
hh=b[1]
print({k:(v['dtype'],v['shape']) for k,v in hh.items() if '.layers.6.attn' in k})
for a in ['pi','opencode','hermes','codex','omp','dsh']:
    s=op(root+a+'/adapter_model.safetensors');c=json.load(open(root+a+'/adapter_config.json'))
    ks=[k for k in s[1] if k!='__metadata__'];par=sum(int(np.prod(s[1][k]['shape'])) for k in ks)
    print(a,len(ks),par,{k:c.get(k) for k in ['r','lora_alpha','use_rslora','use_dora','bias','rank_pattern','alpha_pattern','modules_to_save','base_model_name_or_path','target_modules']},flush=True)
    for m in ['wq_du','wk_dv','wv_dv','wo_ud']:
        q=np.zeros(8)
        for l in range(24):
            p=f'base_model.model.model.llm.layers.{l}.attn.{m}.lora_'
            A=f32(s,p+'A.weight');B=f32(s,p+'B.weight');W=f32(b,f'model.llm.layers.{l}.attn.{m}.weight')
            D=(B@A)*np.float32(2);assert D.shape==W.shape and np.isfinite(D).all()
            M=rb(W+D);G=M-W;N=(G-D).astype(np.float64);D8=D.astype(np.float64)
            # projection on row span of A via Gram inverse
            A8=A.astype(np.float64);C=N@A8.T;inn=(C@np.linalg.inv(A8@A8.T)*C).sum()
            Dq=(rb(B)@rb(A))*np.float32(2)
            q+=[(D8**2).sum(),(W.astype(np.float64)**2).sum(),(N**2).sum(),(G!=0).sum(),W.size,(G*D8).sum(),inn,((Dq-D8)**2).sum()]
        print(f'  {m} rel {100*(q[0]/q[1])**.5:.3f}% changed {100*q[3]/q[4]:.1f}% err {100*(q[2]/q[0])**.5:.1f}% survive {100*q[5]/q[0]:.1f}% span {100*(q[6]/q[0])**.5:.1f}% bfAB {100*(q[7]/q[0])**.5:.3f}%',flush=True)
