"""What survives when LoRA adapters are merged. CPU only, numpy only.
usage: exp-merging.py run L0 L1 OUT.csv | structure OUT.csv | summary OUT_PREFIX IN.csv...
Every method is scored against each parent change W_i = 2*B_i*A_i, per module:
 kept    = <M,W_i>/<W_i,W_i>          1.0 = parent change present at full strength
 foreign = |M - kept*W_i| / |W_i|      size of everything that is not parent i, in units of parent i
 cos     = <M,W_i>/(|M||W_i|)          scale free
 own_err = |(M-W_i)P_i| / |W_i|        error seen only by inputs parent i reads (P_i = row space of A_i)
"""
import sys, json, struct, csv, time, collections
import numpy as np
HF='/path/to/adapters/hf'
NAMES=['pi','opencode','hermes','codex','omp','dsh']
SETS={'six':NAMES,'pair':['opencode','pi']}
MODS=['wq_du','wk_dv','wv_dv','wo_ud']
SCALE=2.0   # alpha 64 / r 32
def reader(p):
    f=open(p,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); mm=np.memmap(p,dtype=np.uint8,mode='r',offset=8+n)
    def get(k):
        a,b=h[k]['data_offsets']; assert h[k]['dtype']=='F32'
        return np.frombuffer(mm[a:b].tobytes(),'<f4').reshape(h[k]['shape'])
    return get
def topk_mask(X,d):
    if d>=1: return X
    a=np.abs(X).ravel(); k=int(round(a.size*d)); t=np.partition(a,a.size-k)[a.size-k]
    return np.where(np.abs(X)>=t,X,0)
def ties(Xs,d):
    """TIES: keep the largest d of entries per tensor, vote sign by the sum, mean of the agreeing entries."""
    s=0;T=[]
    for X in Xs: t=topk_mask(X,d); T.append(t); s=s+t
    sg=np.sign(s); num=np.zeros_like(s); cnt=np.zeros_like(s)
    for t in T:
        ok=(np.sign(t)==sg)&(t!=0); num+=np.where(ok,t,0); cnt+=ok
    return num/np.maximum(cnt,1)
def rsvd(M,r,rng,over=32,it=3):
    Q=np.linalg.qr(M@rng.standard_normal((M.shape[1],r+over)).astype('f4'))[0]
    for _ in range(it): Q=np.linalg.qr(M@np.linalg.qr(M.T@Q)[0])[0]
    U,S,V=np.linalg.svd(Q.T@M,full_matrices=False); return Q@U,S,V
def run(l0,l1,out):
    g={n:reader(f'{HF}/{n}/adapter_model.safetensors') for n in NAMES}; rng=np.random.default_rng(0)
    # global norms for one-number-per-adapter balancing
    gn={}
    for n in NAMES:
        t=0
        for L in range(24):
            for m in MODS:
                k=f'base_model.model.model.llm.layers.{L}.attn.{m}.'; A=g[n](k+'lora_A.weight').astype('f8'); B=g[n](k+'lora_B.weight').astype('f8')
                t+=SCALE**2*np.sum((A@A.T)*(B.T@B))
        gn[n]=np.sqrt(t)
    w=csv.writer(open(out,'w')); w.writerow('set,method,layer,module,parent,dot,pn2,mn2,own_err2'.split(','))
    for L in range(l0,l1):
        for m in MODS:
            k=f'base_model.model.model.llm.layers.{L}.attn.{m}.'
            A={n:g[n](k+'lora_A.weight') for n in NAMES}; B={n:g[n](k+'lora_B.weight') for n in NAMES}
            D={n:SCALE*(B[n]@A[n]) for n in NAMES}
            for sname,ns in SETS.items():
                N=len(ns); r=32
                Qa,Ra=np.linalg.qr(np.concatenate([A[n] for n in ns]).T.astype('f8')); Qb,Rb=np.linalg.qr(np.concatenate([B[n] for n in ns],1).astype('f8'))
                C={n:SCALE*Rb[:,i*r:(i+1)*r]@Ra[:,i*r:(i+1)*r].T for i,n in enumerate(ns)}
                P={n:np.linalg.qr(Ra[:,i*r:(i+1)*r])[0] for i,n in enumerate(ns)}   # row space of A_n in core coordinates
                nr={n:np.linalg.norm(C[n]) for n in ns}
                X={}
                S=sum(C.values()); X['sum (cat, weight 1)']=S; X['cat, weight 1/2']=S/2; X['mean (cat, weight 1/N)']=S/N
                X['sum / sqrt(N)']=S/np.sqrt(N)
                t=np.mean(list(nr.values())); Bm=sum(C[n]*t/nr[n] for n in ns); X['norm balanced per module, sum']=Bm
                t=np.mean([gn[n] for n in ns]); Bg=sum(C[n]*t/gn[n] for n in ns); X['norm balanced per adapter, sum']=Bg
                def cuts(Y,tag):
                    U,s,V=np.linalg.svd(Y)
                    for q in (32,64,96):
                        if q<Y.shape[0]: X[f'{tag}, SVD to rank {q}']=(U[:,:q]*s[:q])@V[:q]
                cuts(S,'sum'); cuts(Bm,'norm balanced per module, sum')
                # trap: average the A and B factors themselves (rank stays 32, cross terms appear)
                X['one shared A: 2*(B1+..+BN)*mean(A), rank 32']=SCALE*sum(Rb[:,i*r:(i+1)*r] for i in range(N))@(sum(Ra[:,i*r:(i+1)*r] for i in range(N))/N).T
                X['mean of factors A and B']=SCALE*(sum(Rb[:,i*r:(i+1)*r] for i in range(N))/N)@(sum(Ra[:,i*r:(i+1)*r] for i in range(N))/N).T
                for name,M in X.items():
                    for n in ns: w.writerow([sname,name,L,m,n,np.sum(M*C[n]),nr[n]**2,np.sum(M*M),np.sum(((M-C[n])@P[n])**2)])
                # check factor form against dense, and cat in f32 against dense sum
                if L==l0:
                    d=sum(D[n] for n in ns); cat=SCALE*np.concatenate([B[n] for n in ns],1)@np.concatenate([A[n] for n in ns])
                    print('check',sname,L,m,'cat vs dense sum rel err %.2e'%(np.linalg.norm(cat-d)/np.linalg.norm(d)),'core vs dense norm rel %.2e'%(abs(np.linalg.norm(S)/np.linalg.norm(d.astype('f8'))-1)),flush=True)
                # dense methods
                Pd={n:np.linalg.qr(A[n].T)[0] for n in ns}
                def score(name,M):
                    mn=float(np.sum(M.astype('f8')**2))
                    for n in ns: w.writerow([sname,name,L,m,n,float(np.vdot(M.astype('f8'),D[n].astype('f8'))),nr[n]**2,mn,float(np.sum(((M-D[n])@Pd[n]).astype('f8')**2))])
                Ds=[D[n] for n in ns]
                for dens in (0.2,0.5,1.0):
                    M=ties(Ds,dens); score(f'TIES density {dens}',M)
                    if dens in (0.2,1.0):
                        U,s,V=rsvd(M,96,rng)
                        for q in (32,96): score(f'TIES density {dens}, SVD to rank {q}',(U[:,:q]*s[:q])@V[:q])
                # trap: TIES on the factors, the way PEFT applies it to lora_A and lora_B
                score('TIES density 0.2 on factors A and B',SCALE*ties([B[n] for n in ns],0.2)@ties([A[n] for n in ns],0.2))
        print('layer',L,time.strftime('%X'),flush=True)
def structure(out):
    """pairwise cosines of A, B and W, norms, and how much of the sum lies beyond rank 32/64/96"""
    g={n:reader(f'{HF}/{n}/adapter_model.safetensors') for n in NAMES}; w=csv.writer(open(out,'w')); w.writerow('kind,layer,module,x,y,value'.split(','))
    acc=collections.defaultdict(float); med=collections.defaultdict(list)
    for L in range(24):
        for m in MODS:
            k=f'base_model.model.model.llm.layers.{L}.attn.{m}.'; A={n:g[n](k+'lora_A.weight').astype('f8') for n in NAMES}; B={n:SCALE*g[n](k+'lora_B.weight').astype('f8') for n in NAMES}
            c=lambda x,y:np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
            Q={n:np.linalg.qr(A[n].T)[0] for n in NAMES}
            def put(kind,x,y,v): w.writerow([kind,L,m,x,y,'%.6g'%v]); med[kind,x,y].append(v)
            for i,x in enumerate(NAMES):
                put('A_std',x,x,A[x].std()); put('A_absmax_times_sqrt_din',x,x,np.abs(A[x]).max()*np.sqrt(A[x].shape[1])); put('A_kurtosis',x,x,np.mean(A[x]**4)/np.mean(A[x]**2)**2)
                for y in NAMES[i:]:
                    ip=np.sum((B[x].T@B[y])*(A[x]@A[y].T)); acc['W',x,y]+=ip
                    if x==y: put('W_norm',x,x,np.sqrt(ip)); continue
                    put('cos_A',x,y,c(A[x],A[y])); put('cos_B',x,y,c(B[x],B[y])); put('rowspace_overlap_A',x,y,np.sum((Q[x].T@Q[y])**2)/32)
                    put('A_move_over_A',x,y,np.linalg.norm(A[x]-A[y])/np.linalg.norm(A[x]))
            for s,ns in SETS.items():
                Ra=np.linalg.qr(np.concatenate([A[n] for n in ns]).T)[1]; Rb=np.linalg.qr(np.concatenate([B[n] for n in ns],1))[1]; sv=np.linalg.svd(Rb@Ra.T,compute_uv=False)**2
                acc['tot',s,0]+=sv.sum()
                # distance of the shared-A shortcut from the exact sum (same number for mean of factors against exact mean)
                N=len(ns); Bs=sum(B[n] for n in ns); Am=sum(A[n] for n in ns)/N; e=max(sum(np.sum((B[x].T@B[y])*(A[x]@A[y].T)) for x in ns for y in ns)-2*sum(np.sum((Bs.T@B[y])*(Am@A[y].T)) for y in ns)+np.sum((Bs.T@Bs)*(Am@Am.T)),0)
                put('shared_A_energy_error',s,s,e/sv.sum()); acc['sharedA',s,s]+=e
                for q in (8,16,32,64,96):
                    if q<len(sv): put('sum_energy_lost_beyond_rank',s,q,sv[q:].sum()/sv.sum()); acc['lost',s,q]+=sv[q:].sum()
    for k,v in med.items(): print(*k,'min %.5g median %.5g max %.5g'%(min(v),np.median(v),max(v)))
    print('GLOBAL norms',{n:round(float(np.sqrt(acc['W',n,n])),4) for n in NAMES})
    for i,x in enumerate(NAMES):
        for y in NAMES[i+1:]: v=acc['W',x,y]/np.sqrt(acc['W',x,x]*acc['W',y,y]); print('GLOBAL cos_W',x,y,'%.4f'%v); w.writerow(['cos_W_global','all','all',x,y,'%.6g'%v])
    for k in list(acc):
        if k[0]=='sharedA': print('GLOBAL shared-A energy error',k[1],'%.4g'%(acc[k]/acc['tot',k[1],0]))
        if k[0]=='lost': print('GLOBAL energy of the sum beyond rank',k[1],k[2],'%.4g'%(acc[k]/acc['tot',k[1],0]))
def summary(prefix,files):
    R=[]
    for f in files: R+=list(csv.DictReader(open(f)))
    keys=[]; acc=collections.defaultdict(lambda:[0,0,0,0]); per=collections.defaultdict(list); 
    for r in R:
        v=[float(r[c]) for c in ('dot','pn2','mn2','own_err2')]; q=(r['set'],r['method'],r['parent'])
        if q not in acc: keys.append(q)
        a=acc[q]
        for i in range(4): a[i]+=v[i]
        per[q].append((v[0]/v[1], np.sqrt(max(v[2]-v[0]**2/v[1],0)/v[1])))
    o=csv.writer(open(prefix+'-summary.csv','w')); o.writerow('set,method,parent,modules,kept,foreign,cos,own_err,merge_norm_over_parent,kept_median_module,kept_min_module,kept_max_module,foreign_median_module'.split(','))
    agg=collections.OrderedDict()
    for q in keys:
        d,p,mn,e=acc[q]; k=np.array([x[0] for x in per[q]]); f=np.array([x[1] for x in per[q]])
        row=[d/p,np.sqrt(max(mn-d*d/p,0)/p),d/np.sqrt(p*mn),np.sqrt(e/p),np.sqrt(mn/p)]
        o.writerow([*q,len(k)]+['%.4f'%x for x in row+[np.median(k),k.min(),k.max(),np.median(f)]]); agg.setdefault(q[:2],{})[q[2]]=row
    for (s,m),d in agg.items():
        print(s,'|',m); print('    kept   ',' '.join(f'{n}={v[0]:.3f}' for n,v in d.items())); print('    foreign',' '.join(f'{n}={v[1]:.3f}' for n,v in d.items())); print('    cos    ',' '.join(f'{n}={v[2]:.3f}' for n,v in d.items())); print('    own_err',' '.join(f'{n}={v[3]:.3f}' for n,v in d.items()))
if __name__=='__main__':
    if sys.argv[1]=='structure': structure(sys.argv[2])
    elif sys.argv[1]=='run': run(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
    else: summary(sys.argv[2],sys.argv[3:])
