# summarise tap_probes json: mean over texts (equal weight) and per-text table
import sys, json, numpy as np
J=json.load(open(sys.argv[1])); tags=J['tags']; R=J['res']; B=J['base']
def agg(per,m): return np.mean([per[t][m] for t in tags])
print('texts',tags,'n',J['n'],'cands',J['ncand']); print('head ceiling k=1 (full vocab):',{t:{k:round(v,3) for k,v in c.items()} for t,c in J['ceiling'].items()})
for mode in ('z','g','L'):
  print(f'\n== mode {mode}: ccos | top1 | top5 | mrr  for k=1..4 (mean over held-out texts)')
  for key in sorted({k.split('|')[1] for k in R if k.startswith(mode+'|')}, key=lambda s:(('+' in s or '[' in s or s=='all14'), s)):
    row=[]
    for k in range(1,5):
      p=R[f'{mode}|{key}|k{k}']; row.append('%.3f %.2f %.2f %.3f'%(agg(p,'ccos'),agg(p,'top1'),agg(p,'top5'),agg(p,'mrr')))
    print('%-18s'%key,' || '.join(row))
print('\n== baselines')
for key in B:
  p=B[key]; print('%-16s ccos %.3f top1 %.2f top5 %.2f mrr %.3f'%(key,agg(p,'ccos'),agg(p,'top1'),agg(p,'top5'),agg(p,'mrr')))

print('\n== per-text MRR, L family (y-lens + ridge(S)) and z ridge, k=1..4')
for fam,keys in (('L',['L','L+x0','L+tap4','L+tap22','L+tap40','L+B3^2','L+f46','L+B4','L+inc[4,22,40]','L+rh[x0,40,41,46]']),('z',['x0','tap4','tap22','tap40','B3^2','f46','y'])):
  for key in keys:
    for k in range(1,5):
      p=R[f'{fam}|{key}|k{k}']; print('%s %-20s k%d '%(fam,key,k)+' '.join('%s %.3f'%(t[:6],p[t]['mrr']) for t in tags)+'  lam '+' '.join('%.3g'%p[t]['lam'] for t in tags))
