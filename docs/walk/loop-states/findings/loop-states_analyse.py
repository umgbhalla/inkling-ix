import numpy as np,json,struct,sys
np.set_printoptions(precision=3,suppress=True,linewidth=200)
Z=np.load('/Users/umang/.claude/jobs/4e80c85d/tmp/runs/test16.npz')
CK='/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
f=open(CK,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
def W(k):
  m=H[k]; a,b=m['data_offsets']
  if m['dtype']=='F32': return np.array(np.memmap(CK,np.float32,'r',base+a,(b-a)//4)).reshape(m['shape'])
  u=np.memmap(CK,np.uint16,'r',base+a,(b-a)//2).reshape(m['shape']); return u
def bf2f(u): return (np.asarray(u).astype(np.uint32)<<16).view(np.float32)
g=lambda v,k: Z['%02d.%s'%(v,k)].astype(np.float64)
T=16
x0=g(0,'partial_in'); B1=g(5,'partial_out')
B2=[g(6+12*p+5,'partial_out') for p in range(3)]
B3=[g(17+12*p,'partial_out') for p in range(3)]
B4=g(47,'partial_out'); y=Z['y'].astype(np.float64)
chk={}
for p in range(3):
  chk['B1==pin(%d)'%(6+12*p)]=np.abs(g(6+12*p,'partial_in')-B1).max()
  chk['B2^%d==pin(%d)'%(p,12+12*p)]=np.abs(g(12+12*p,'partial_in')-B2[p]).max()
chk['B3^2==pin(42)']=np.abs(g(42,'partial_in')-B3[2]).max()
print('CHECKS',chk)
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/Users/umang/models/Inkling-2-Mini-Instruct/tokenizer.json')
toks=[int(t) for t in Z['tokens']]; strs=[tok.decode([t]) for t in toks]
print('TOKENS',list(zip(range(T),strs)))
rms=lambda s: np.sqrt((s**2).mean(-1))
def cos(a,b): return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
states={'x0':x0,'B1':B1,'B2^0':B2[0],'B2^1':B2[1],'B2^2':B2[2],'B3^0':B3[0],'B3^1':B3[1],'B3^2':B3[2],'B4':B4,'y':y,
 'inc.f4':g(4,'partial_out'),'inc.f22':g(22,'partial_out'),'inc.f40':g(40,'partial_out'),'rh.f46':g(46,'partial_out')}
print('\nRMS per token')
for k,s in states.items(): print('%-8s'%k, rms(s).round(2), 'med %.2f'%np.median(rms(s)))
print('\nPASS CONVERGENCE per token')
for nm,S in (('B2',B2),('B3',B3)):
  for a,b in ((0,1),(1,2),(0,2)):
    c=cos(S[a],S[b]); r=np.linalg.norm(S[b]-S[a],axis=-1)/np.linalg.norm(S[a],axis=-1); nr=np.linalg.norm(S[b],axis=-1)/np.linalg.norm(S[a],axis=-1)
    print(nm,a,'->',b,'cos',c.round(3),'| relD',r.round(3),'| normratio',nr.round(3),'| med cos %.3f relD %.3f (tok1-15: cos %.3f relD %.3f)'%(np.median(c),np.median(r),np.median(c[1:]),np.median(r[1:])))
  d01=S[1]-S[0]; d12=S[2]-S[1]
  print(nm,'contraction |d12|/|d01|',(np.linalg.norm(d12,axis=-1)/np.linalg.norm(d01,axis=-1)).round(3),'cos(d01,d12)',cos(d01,d12).round(3))
print('\nCROSS-STATE cos (median over tokens 1..15)')
ks=list(states); M=np.array([[np.median(cos(states[a],states[b])[1:]) for b in ks] for a in ks])
print('        '+' '.join('%7s'%k for k in ks))
for i,a in enumerate(ks): print('%-8s'%a,' '.join('%7.3f'%v for v in M[i]))
def pr(X):
  s=np.linalg.svd(X,compute_uv=False); s2=s**2; return s2.sum()**2/(s2**2).sum(), s2[0]/s2.sum()
print('\nTOKEN SPECIFICITY / EFFECTIVE RANK (all 16 | tokens 1..15)')
for k,s in states.items():
  out=[]
  for X in (s,s[1:]):
    mu=X.mean(0); fv=((X-mu)**2).sum(-1).mean()/(X**2).sum(-1).mean()
    Xn=X/np.linalg.norm(X,axis=-1,keepdims=True); C=Xn@Xn.T; mpc=(C.sum()-len(X))/(len(X)*(len(X)-1))
    pr_raw,top=pr(X); pr_n,_=pr(Xn); pr_c,_=pr(Xn-Xn.mean(0))
    out.append('fracVar %.3f meanPairCos %.3f PR %.2f PRnorm %.2f PRcentered %.2f top1share %.3f'%(fv,mpc,pr_raw,pr_n,pr_c,top))
  print('%-8s'%k,' || '.join(out))
print('\nMASSIVE DIMS (top3 by mean|x|, share of mean sq norm)')
for k,s in states.items():
  m=np.abs(s[1:]).mean(0); idx=np.argsort(-m)[:3]; sh=(s[1:,idx]**2).sum()/(s[1:]**2).sum()
  print('%-8s'%k, idx, m[idx].round(2), 'share %.3f'%sh, '| tok0 top dims', np.argsort(-np.abs(s[0]))[:3], 'tok0 rms %.2f'%rms(s[0]))
# AttnRes weights
def ar_w(src,q):
  X=np.stack(src)  # N,T,H
  r=1/np.sqrt((X**2).mean(-1)+1e-6)  # N,T
  qq=q/np.sqrt(2304.)
  l=np.einsum('nth,h->nt',X,qq)*r; l-=l.max(0); e=np.exp(l); return e/e.sum(0)
Qc=W('model.llm.middle_cycle_cross_pass_queries'); Kc=W('model.llm.middle_cycle_cross_pass_kv_queries')
print('\nMESSAGE BANK weights on B2^(p-1) (rest on B3^(p-1)); mean over tokens 1..15 [min,max over tokens]')
for p in (1,2):
  bank=[B2[p-1],B3[p-1]]
  for j in range(12):
    row=[]
    for nm,q in (('att',Qc[2*j]),('k',Kc[2*j]),('v',Kc[2*j+1]),('mlp',Qc[2*j+1])):
      w=ar_w(bank,q)[0][1:]; row.append('%s %.2f[%.2f,%.2f]'%(nm,w.mean(),w.min(),w.max()))
    print('p%d L%d'%(p,6+j),' '.join(row))
# message bank vector itself: how far is m from B2 vs B3 normed; also how different bank1 vs bank2 message
print('\nDEPTH AttnRes weights (attn query row 0 / mlp query), mean over tokens 1..15')
def blocks_at(v):
  if v<6: l=v; return l,([] if l==0 else [x0]), g(v,'partial_in')
  if v<42:
    p=(v-6)//12; l=6+(v-6)%12
    bl=[x0] if l==6 else ([x0,B1] if l<=12 else [x0,B1,B2[p]])
    return l,bl,g(v,'partial_in')
  l=18+(v-42); bl=[x0,B1,B2[2]] if l==18 else [x0,B1,B2[2],B3[2]]
  return l,bl,g(v,'partial_in')
for v in range(1,48):
  l,bl,P=blocks_at(v)
  q=W('model.llm.attn_res.attn_queries.%d'%(l-1)); q=q[0] if q.ndim==2 else q
  wa=ar_w(bl+[P],q)[:,1:].mean(1)
  A=g(v,'A'); bnd=(l%6==0)
  src=bl+([P,A] if bnd else [P+A]) if bl else None
  wm=ar_w(src,W('model.llm.attn_res.mlp_queries.%d'%l))[:,1:].mean(1)
  print('v%02d L%02d attn'%(v,l),wa.round(3),' mlp',wm.round(3))
wo=ar_w([x0,B1,B2[2],B3[2],B4],W('model.llm.attn_res.output_query'))
print('OUTPUT query weights [x0,B1,B2^2,B3^2,B4] mean tok1..15',wo[:,1:].mean(1).round(3),'tok0',wo[:,0].round(3))
# logit lens
nw=bf2f(W('model.llm.norm.weight')); U=W('model.llm.unembed.weight'); V=200058
def head(X):
  Xn=(X/np.sqrt((X**2).mean(-1,keepdims=True)+1e-6)*nw).astype(np.float32)
  best=np.full(len(X),-1e30); arg=np.zeros(len(X),int); 
  lse=np.zeros(len(X))
  allz=[]
  for s in range(0,V,25000):
    e=min(V,s+25000); Uc=bf2f(U[s:e]); L=Xn@Uc.T; L=30*np.tanh(L/30); allz.append(L)
  L=np.concatenate(allz,1); return L
def exitmix(bl):
  w=ar_w(bl,W('model.llm.attn_res.output_query')); r=[1/np.sqrt((b**2).mean(-1,keepdims=True)+1e-6) for b in bl]
  return sum(w[i][:,None]*r[i]*bl[i] for i in range(len(bl)))
Lf=head(y*1.0); tf=Lf.argmax(1); Pf=np.exp(Lf-Lf.max(1,keepdims=True)); Pf/=Pf.sum(1,keepdims=True)
print('\nFINAL top1 per token', [tok.decode([int(t)]) for t in tf])
print('next tokens        ', strs[1:]+['-'])
print('final top1==next (1..14):', sum(int(tf[i])==toks[i+1] for i in range(T-1)),'/',T-1)
lens={'x0':x0,'B1':B1,'exit0':exitmix([x0,B1,B2[0],B3[0]]),'exit1':exitmix([x0,B1,B2[1],B3[1]]),'exit2':exitmix([x0,B1,B2[2],B3[2]]),
 'B2^2':B2[2],'B3^2':B3[2],'B4':B4,'inc.f40':states['inc.f40'],'rh.f46':states['rh.f46'],'y':y}
def kl(Lx):
  P=np.exp(Lx-Lx.max(1,keepdims=True)); P/=P.sum(1,keepdims=True); return (Pf*(np.log(Pf+1e-30)-np.log(P+1e-30))).sum(1)
print('LOGIT LENS: top1 agreement with final, KL(final||lens) median, next-token hit (tok0..14), example top1s')
for k,X in lens.items():
  L=head(X); t=L.argmax(1)
  print('%-8s agree %2d/16 KLmed %.2f nextHit %2d/15'%(k,(t==tf).sum(),np.median(kl(L)),sum(int(t[i])==toks[i+1] for i in range(T-1))), [tok.decode([int(a)]) for a in t[:16]])
