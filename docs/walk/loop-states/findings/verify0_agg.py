import json,numpy as np
J=json.load(open('verify0.json'))
def rank(a): return np.argsort(np.argsort(a)).astype(float)
tags=['t1_prose64','t2_code64','t3_chat64','t4_num64','t5_rep64','t6_test16bos']
rows={}
for t in tags:
  for k,v in J[t]['_rows'].items(): rows.setdefault(k,[]).extend(v)
R={k:np.array(v) for k,v in rows.items()}
c=R['cls']; word=np.isin(c,['content','func'])
print('n',len(c),{k:int((c==k).sum()) for k in set(c)})
for k in ['p1_L8_v','p2_L8_v','p1_L9_v','p2_L9_v','p1_L9_k','p2_L9_k','p1_L14_v','p2_L14_v','p1_L15_v','p2_L15_v','p1_L12_attn','p2_L13_attn','p1_L12_v','p1_L13_v','p2_L12_v']:
  w=R[k]; s={cl:round(float(w[c==cl].mean()-w[word].mean()),3) for cl in ['digit','sym','punct','space','content','func']}
  print(k,'mean',round(float(w.mean()),3),'max',float(w.max()),'shift_vs_word',s)
# per-text L9 v p1
for t in tags: m=R['tag']==t; print(t,'p1L9v',round(float(R['p1_L9_v'][m].mean()),3),'p2L9v',round(float(R['p2_L9_v'][m].mean()),3))
# within T4: digits vs words
m=R['tag']=='t4_num64'
for k in ['p1_L9_v','p2_L9_v','p1_L15_v','p2_L15_v']: print('T4',k,'digit',R[k][m&(c=='digit')].mean().round(3),'word',R[k][m&word].mean().round(3),'n',(m&word).sum())
m=R['tag']=='t2_code64'
for k in ['p1_L9_v','p2_L9_v']: print('T2',k,'sym',R[k][m&(c=='sym')].mean().round(3),'word',R[k][m&word].mean().round(3))
# position control for digit effect: within T4 only, partial vs position; and content-vs-func
for k in ['p1_L9_v','p1_L8_v','p2_L15_v']: print(k,'content',R[k][c=='content'].mean().round(3),'func',R[k][c=='func'].mean().round(3))
# convergence pooled (t1-t5, rank-normalised per text)
from itertools import chain
a=[];b=[];pp=[]
for t in tags[:5]:
  r=J[t]['_rows']; L=np.array(r['loss']); x=np.array(r['rB2']); n=len(L)-1  # drop last (loss -1)
  a+=list(rank(x[:n])/n); b+=list(rank(L[:n])/n); pp+=list(np.arange(n)/n)
a,b,pp=map(np.array,(a,b,pp))
print('pooled rho rB2-loss',np.corrcoef(rank(a),rank(b))[0,1])
X=np.c_[np.ones_like(pp),rank(pp)]; res=lambda y: y-X@np.linalg.lstsq(X,y,rcond=None)[0]
print('pooled partial rho | pos',np.corrcoef(res(rank(a)),res(rank(b)))[0,1], 'N',len(a))
ex={e:np.mean([J[t]['exit_agree'][e] for t in tags[:5]]) for e in ['exit0','exit1','exit2','B4']}
print('exit mean over t1-t5 (unweighted)',ex)
