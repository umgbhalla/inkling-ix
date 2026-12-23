import sys,itertools,numpy as np
from pathlib import Path
P={f.stem[3:]:np.load(f).astype(float) for f in sorted(Path(sys.argv[1]).glob("cq-*.npy"))}
for a,b in itertools.permutations(P,2):
    k=(np.exp(P[a])*(P[a]-P[b])).sum(-1); o=np.sort(k)
    print(a,"->",b,"mean %.4f median %.4f max %.3f mean-without-top5 %.4f top1diff %d"%(k.mean(),np.median(k),k.max(),o[:-5].mean(),(P[a].argmax(-1)!=P[b].argmax(-1)).sum()))
