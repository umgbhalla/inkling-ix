import json,struct,subprocess,sys,numpy as np,ml_dtypes
bfT=ml_dtypes.bfloat16; f8=ml_dtypes.float8_e4m3fn
B="/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"; H="/path/to/adapters/hf/"
def hdr(p):
    with open(p,"rb") as f: n=struct.unpack("<Q",f.read(8))[0]; return json.loads(f.read(n)),8+n
def rd(p,h,k,dt,sl=None):
    a,b=h[0][k]["data_offsets"]; s=h[0][k]["shape"]
    if sl is not None: st=(b-a)//s[0]; a,b,s=a+sl*st,a+(sl+1)*st,s[1:]
    with open(p,"rb") as f: f.seek(h[1]+a); return np.frombuffer(f.read(b-a),dt).reshape(s)
hb=hdr(B); N=["pi","opencode","hermes","codex","omp","dsh"]; ha={n:hdr(H+n+"/adapter_model.safetensors") for n in N}
at=[k for k in hb[0] if ".attn.w" in k and k.split(".")[-2] in("wq_du","wk_dv","wv_dv","wo_ud") and k.startswith("model.llm.layers.")]
print("attn",len(at),{hb[0][k]["dtype"] for k in at},"adapter tensors",{n:(len(h[0])-("__metadata__" in h[0]),{v["dtype"] for q,v in h[0].items() if q!="__metadata__"}) for n,h in ha.items()})
R={}; F={}
for k in at:
    W=rd(B,hb,k,bfT).astype(np.float32); q="base_model.model."+k[:-7]; tot=0
    for n in N+["mean6"]:
        p=H+n+"/adapter_model.safetensors"
        if n=="mean6": D=tot/6
        else:
            A=rd(p,ha[n],q+".lora_A.weight",np.float32); Bb=rd(p,ha[n],q+".lora_B.weight",np.float32); D=2*(Bb@A); tot=tot+D
        assert D.shape==W.shape
        for s in (1,.5):
            d=D*np.float32(s); g=(W+d).astype(bfT).astype(np.float32)-W; dd=np.vdot(d,d,)
            back=((g+W)-d).astype(bfT).astype(np.float32)
            R.setdefault((n,s),[]).append((np.sqrt(dd)/np.linalg.norm(W),np.vdot(g,d)/dd,np.linalg.norm(g-d)/np.sqrt(dd),(back!=W).mean()))
            if n=="opencode" and s==1:
                g=(W+d).astype(np.float16).astype(np.float32)-W; R.setdefault("fp16",[]).append((0,np.vdot(g,d)/dd,np.linalg.norm(g-d)/np.sqrt(dd),0))
for k,v in R.items(): v=np.array(v); print(k,"median rel,kept,err,notrestored",np.round(np.median(v,0),5),"range kept",v[:,1].min().round(3),v[:,1].max().round(3))
U="https://huggingface.co/nakranivaibhav/Inkling-2-Mini-opencode-rl/resolve/b228f7dd5d5891615e9f4c1a0da86db6b08839c2/adapter_model.safetensors"
def get(a,b):
    r=subprocess.run(["curl","-sSfL","-m","60","-r",f"{a}-{b-1}",U],capture_output=True,check=True).stdout; assert len(r)==b-a; return r
n=struct.unpack("<Q",get(0,8))[0]; h=json.loads(get(8,8+n)); print(list(h)[:4],json.dumps(h.get("__metadata__"))); 
def fa(k,c):
    i=h[k];a,b=i["data_offsets"];st=(b-a)//i["shape"][0]; return np.frombuffer(get(8+n+a,8+n+a+c*st),np.float32).reshape(c,*i["shape"][1:])
G=np.array([0,.5,1,1.5,2,3,4,6]+[-0.,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
for l in (3,12,18,21):
  q=f"language_model.layers.{l}.mlp.experts."; P=f"model.llm.layers.{l}.mlp.experts."
  a1,a3,b2=(fa(q+x,1)[0] for x in("w1.lora_A.weight","w3.lora_A.weight","w2.lora_B.weight")); b1,b3,a2=(fa(q+x,3) for x in("w1.lora_B.weight","w3.lora_B.weight","w2.lora_A.weight"))
  for e in range(3):
    D13=np.empty((2*b1.shape[1],a1.shape[1]),np.float32); D13[0::2]=b1[e]@a1; D13[1::2]=b3[e]@a3
    for m,D in(("w13",D13),("w2",b2@a2[e])):
      if l<20:
        c=rd(B,hb,P+m+"_weight",np.uint8,e); s=rd(B,hb,P+m+"_weight_scale",np.uint8,e).view(f8).astype(np.float32); am=rd(B,hb,P+m+"_weight_amax",np.float32)[e]; de=rd(B,hb,P+m+"_weight_outer_scale_denominator",np.float32)[0]
        v=np.empty((c.shape[0],c.shape[1]*2),np.uint8); v[:,::2]=c&15; v[:,1::2]=c>>4; u=np.repeat(s*(am/de),16,1); x=G[v]*u
        ax=np.abs(G[v]); half=np.where(ax<2,.25,.5)*u  # least move to the nearest boundary (toward zero side at 2 is .25)
        half=np.where(ax==2,.25*u,half); half=np.where(ax==4,.5*u,half); half=np.where(ax==6,1*u,half)
        r=np.abs(D)/np.where(half>0,half,np.inf); print(l,e,m,"nvfp4 rel",np.linalg.norm(D)/np.linalg.norm(x),"values past boundary at s=1",int((r>1).sum()),"max |D|/half-step",r.max())
      else:
        c=rd(B,hb,P+m+"_weight",np.uint8,e).view(f8).astype(np.float32); s=rd(B,hb,P+m+"_weight_scale",np.uint8,e).astype(int)-127; u=np.repeat(np.ldexp(np.float32(1),s),32,1); x=c*u
        g=((x+D)/u).astype(f8).astype(np.float32)*u-x; print(l,e,m,"mxfp8 rel",np.linalg.norm(D)/np.linalg.norm(x),"kept",np.vdot(g,D)/np.vdot(D,D),"moved",(g!=0).mean())
