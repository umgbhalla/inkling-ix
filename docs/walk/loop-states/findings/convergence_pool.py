#!/usr/bin/env python3
"""Pool convergence_<tag>.json per-token rows; print compact tables."""
import json,numpy as np,os,sys
D=os.path.dirname(os.path.abspath(__file__))
TAGS=['t1_prose64','t2_code64','t3_chat64','t4_num64','t5_rep64','t6_test16bos','test16']
def spear(a,b):
  ra=np.argsort(np.argsort(a)); rb=np.argsort(np.argsort(b)); return float(np.corrcoef(ra,rb)[0,1])
def auc(s,l):
  p=s[l]; n=s[~l]; return float((p[:,None]>n[None,:]).mean()+0.5*(p[:,None]==n[None,:]).mean())
out={}
rows=[]
for t in TAGS:
  R=json.load(open(f'{D}/convergence_{t}.json'))
  m=R['median']; L=R['lens']
  out[t]=dict(T=R['T'],loss=round(R['loss_mean'],3),top1=round(R['top1_next'],3),B2r=round(m['B2_ratio'],3),B3r=round(m['B3_ratio'],3),B2cos=round(m['B2_cos12'],3),B3cos=round(m['B3_cos12'],3),
    rho_B2r_loss=round(R['spearman_vs_loss']['B2_ratio'],2),rho_B3r_loss=round(R['spearman_vs_loss']['B3_ratio'],2),rho_B3cos_loss=round(R['spearman_vs_loss']['B3_cos12'],2),
    rho_B2r_H=round(R['spearman_vs_entropy']['B2_ratio'],2),rho_B3r_H=round(R['spearman_vs_entropy']['B3_ratio'],2),
    auc_B2r=round(R['auc_low_ratio_predicts_lowloss']['B2_ratio'],2),auc_B3r=round(R['auc_low_ratio_predicts_lowloss']['B3_ratio'],2),auc_p1=round(R['auc_baseline_final_top1prob'],2),
    lens={k:(round(v['agree_final'],2),round(v['next_hit'],2),round(v['KL_med'],2)) for k,v in L.items()},
    e1_auc_B2r=round(L['exit1']['auc_ratio_predicts_agree']['B2_ratio'],2),e1_auc_B3r=round(L['exit1']['auc_ratio_predicts_agree']['B3_ratio'],2),e1_auc_p1=round(L['exit1']['auc_finalp1_predicts_agree'],2),
    e1_by_Htercile=[round(x,2) for x in R['exit1_agree_by_entropy_tercile']],ratio_by_Htercile={k:[round(x,2) for x in v] for k,v in R['ratio_by_entropy_tercile'].items()},
    by_type={k:{kk:(round(vv,3) if isinstance(vv,float) else vv) for kk,vv in v.items()} for k,v in R['by_type'].items()},
    repeat=R.get('repeat'))
  if R['T']>32:
    for r in R['per_token'][1:]: rows.append((t,r))
# pooled over 64-token texts, with per-text rank normalisation
def col(k): return np.array([r[k] for _,r in rows],float)
tg=np.array([t for t,_ in rows])
def rnk(x):
  z=np.zeros_like(x)
  for t in set(tg):
    s=tg==t; z[s]=np.argsort(np.argsort(x[s]))/(s.sum()-1)
  return z
loss=col('loss'); B2=col('B2r'); B3=col('B3r'); B3c=col('B3cos'); e1=np.array([r['e1'] for _,r in rows]); e2=np.array([r['e2'] for _,r in rows]); e0=np.array([r['e0'] for _,r in rows])
low=rnk(loss)<0.5
P=dict(n=len(rows),rho_B2r_loss=spear(rnk(B2),rnk(loss)),rho_B3r_loss=spear(rnk(B3),rnk(loss)),rho_B3cos_loss=spear(rnk(B3c),rnk(loss)),
  auc_lowB2r_lowloss=auc(-rnk(B2),low),auc_lowB3r_lowloss=auc(-rnk(B3),low),auc_highB3cos_lowloss=auc(rnk(B3c),low),
  auc_lowB2r_e1agree=auc(-rnk(B2),e1),auc_lowB3r_e1agree=auc(-rnk(B3),e1),
  e_agree=dict(e0=float(e0.mean()),e1=float(e1.mean()),e2=float(e2.mean()),e1_given_e0=float(e1[e0].mean()),e1_given_not_e0=float(e1[~e0].mean()),
   any_exit=float((e0|e1|e2).mean()),e2_given_e1=float(e2[e1].mean())),
  loss_when_e1agree=float(loss[e1].mean()),loss_when_e1disagree=float(loss[~e1].mean()),
  B2r_q=[float(x) for x in np.percentile(B2,[10,50,90])],B3r_q=[float(x) for x in np.percentile(B3,[10,50,90])],
  frac_B2r_lt1=float((B2<1).mean()),frac_B3r_lt1=float((B3<1).mean()))
out['POOLED_64']=P
print(json.dumps(out,indent=None))
