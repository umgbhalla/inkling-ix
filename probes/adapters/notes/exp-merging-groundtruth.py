"""Which formula made harness-hub/Qwen3.8-27B-super-adapter? Reads every third layer (22 of 64) by byte range.
usage: exp-merging-groundtruth.py fetch DIR | solve DIR OUT.csv"""
import sys, json, struct, csv, itertools, os, urllib.request
import numpy as np
M={'super':('super-adapter','a7300a2a023afec7e7a629a377452d08129f7fe2'),'pi':('pi-adapted','e2cfb6e6300c344aa9d5dca5201fd0a90ec114d7'),
   'hermes':('hermes-adapted','bcf89b300f81f89715fe357e4e2f7bafee32a043'),'opencode':('opencode-adapted','81b37e96be2c3a49a86ee54ec127a98a3949ccd3')}
PAR=['pi','hermes','opencode']; LAYERS=set(range(0,64,3)); SC=2.0  # all four configs: alpha/r = 2
def url(m): return 'https://huggingface.co/harness-hub/Qwen3.8-27B-%s/resolve/%s/adapter_model.safetensors'%M[m]
def rng(u,a,b):
    for t in range(4):
        try:
            d=urllib.request.urlopen(urllib.request.Request(u,headers={'Range':'bytes=%d-%d'%(a,b)}),timeout=120).read()
            assert len(d)==b-a+1; return d
        except Exception as e:
            if t==3: raise
def lay(k): return int(k.split('.layers.')[1].split('.')[0])
def fetch(d):
    tot=0
    for m in M:
        u=url(m); n=struct.unpack('<Q',rng(u,0,7))[0]; h=json.loads(rng(u,8,7+n)); h.pop('__metadata__',None)
        ks=sorted((k for k in h if lay(k) in LAYERS),key=lambda k:h[k]['data_offsets'][0])
        runs=[]
        for k in ks:
            a,b=h[k]['data_offsets']
            if runs and runs[-1][1]==a and b-runs[-1][0]<64e6: runs[-1][1]=b; runs[-1][2].append(k)
            else: runs.append([a,b,[k]])
        out={}; body=b''; f=open(f'{d}/{m}.body','wb'); off=0
        for a,b,kk in runs:
            f.write(rng(u,8+n+a,8+n+b-1))
            for k in kk: x,y=h[k]['data_offsets']; out[k]={'dtype':h[k]['dtype'],'shape':h[k]['shape'],'data_offsets':[off+x-a,off+y-a]}
            off+=b-a
        f.close(); json.dump(out,open(f'{d}/{m}.json','w')); tot+=off; print(m,len(ks),'tensors',off,'bytes',flush=True)
    print('total bytes',tot)
def solve(d,out):
    H={m:json.load(open(f'{d}/{m}.json')) for m in M}; mm={m:np.memmap(f'{d}/{m}.body',dtype='<f4',mode='r') for m in M}
    def get(m,k): h=H[m][k]; assert h['dtype']=='F32'; a,b=h['data_offsets']; return np.array(mm[m][a//4:b//4]).reshape(h['shape'])
    mods=sorted({k.rsplit('.lora_',1)[0] for k in H['super']}); w=csv.writer(open(out,'w'))
    w.writerow(['module']+['A_block_owner','A_scale','A_resid','A_bitexact','B_scale','B_resid','B_bitexact']*0+[f'{p}_{c}' for p in PAR for c in ('block','a','a_resid','b','b_resid','weight')]+['bitexact_cat_half']+[f'lsq_{p}' for p in PAR]+['lsq_resid']+['err_sum','err_half','err_mean','err_normbal_mean','err_svd32_half','err_svd64_half','err_mean_of_factors']+['cos_pi_hermes','cos_pi_opencode','cos_hermes_opencode'])
    rows=[]
    for q in mods:
        As,Bs=get('super',q+'.lora_A.weight'),get('super',q+'.lora_B.weight'); A={p:get(p,q+'.lora_A.weight') for p in PAR}; B={p:get(p,q+'.lora_B.weight') for p in PAR}
        assert As.shape[0]==96
        # 1. factor level: which 32-row block is which parent, and with what factor
        info={}; exact=True
        for p in PAR:
            best=None
            for j in range(3):
                X=As[32*j:32*j+32]; a=np.vdot(A[p],X)/np.vdot(A[p],A[p]); ra=np.linalg.norm(X-a*A[p])/np.linalg.norm(X)
                Y=Bs[:,32*j:32*j+32]; b=np.vdot(B[p],Y)/np.vdot(B[p],B[p]); rb=np.linalg.norm(Y-b*B[p])/np.linalg.norm(Y)
                if best is None or ra+rb<best[2]+best[4]: best=(j,a,ra,b,rb)
            j,a,ra,b,rb=best; info[p]=best
        order=sorted(PAR,key=lambda p:info[p][0]); half=np.float32(0.5)
        for ca,cb in ((half,1),(1,half)):
            e=np.array_equal(As,np.concatenate([ca*A[p] for p in order])) and np.array_equal(Bs,np.concatenate([cb*B[p] for p in order],1))
            if e: exact='A' if cb is not half and ca is half else 'B'; break
        else: exact='no'
        # 2. formula blind: only the products count. least squares of the merge on the three parents
        f8=lambda x:x.astype('f8'); AA={**{p:f8(A[p]) for p in PAR},'s':f8(As)}; BB={**{p:SC*f8(B[p]) for p in PAR},'s':SC*f8(Bs)}
        ip=lambda x,y:np.sum((BB[x].T@BB[y])*(AA[x]@AA[y].T))
        G=np.array([[ip(x,y) for y in PAR] for x in PAR]); v=np.array([ip(x,'s') for x in PAR]); s2=ip('s','s'); c=np.linalg.solve(G,v)
        Qa,Ra=np.linalg.qr(np.concatenate([AA[p] for p in PAR]+[AA['s']]).T); Qb,Rb=np.linalg.qr(np.concatenate([BB[p] for p in PAR]+[BB['s']],1))
        C=[Rb[:,32*i:32*i+32]@Ra[:,32*i:32*i+32].T for i in range(3)]; S=Rb[:,96:]@Ra[:,96:].T; T=sum(C); ns=np.linalg.norm(S); err=lambda Y:np.linalg.norm(S-Y)/ns
        U,sv,V=np.linalg.svd(T/2); nn=[np.linalg.norm(x) for x in C]; t=np.mean(nn)
        mf=sum(Rb[:,32*i:32*i+32] for i in range(3))/3@(sum(Ra[:,32*i:32*i+32] for i in range(3))/3).T
        errs=[err(T),err(T/2),err(T/3),err(sum(x*t/y for x,y in zip(C,nn))/3),err((U[:,:32]*sv[:32])@V[:32]),err((U[:,:64]*sv[:64])@V[:64]),err(mf)]
        cs=[G[i,j]/np.sqrt(G[i,i]*G[j,j]) for i,j in ((0,1),(0,2),(1,2))]
        row=[q]
        for p in PAR: j,a,ra,b,rb=info[p]; row+=[j,a,ra,b,rb,a*b]
        row+=[exact,*c,err(sum(x*y for x,y in zip(c,C))),*errs,*cs]; w.writerow(row); rows.append(row)
    hd=next(csv.reader(open(out))); print('modules',len(rows))
    for i,h in enumerate(hd[1:],1):
        x=[r[i] for r in rows]
        if isinstance(x[0],str): print(h,{v:x.count(v) for v in set(x)})
        else: print('%-22s min %.6g median %.6g max %.6g'%(h,min(x),np.median(x),max(x)))
if __name__=='__main__':
    if sys.argv[1]=='fetch': os.makedirs(sys.argv[2],exist_ok=True); fetch(sys.argv[2])
    else: solve(sys.argv[2],sys.argv[3])
