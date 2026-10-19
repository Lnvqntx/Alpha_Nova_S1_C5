"""Full-history reconstruction: corr of v7, v9, v5, v3, v2, demo predictions with each smoothed bank feature."""
import sys; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return float(((a*b).sum(1)[ok]/den[ok]).mean())
rows=[]
for p in ('031','016'):
    Z=np.load(f'cache/fb_{p}.npz'); n=len(Z['X']); st=max(6000,n-34000)
    R={k:np.load(f'cache/ref_{k}_{p}.npy') for k in ('v5','v7','v9','v3','v2','demo')}
    for k in [k for k in Z.files if k not in ('X','T')]:
        for sp in (24,168,600):
            S=ewm_np(Z[k].astype(float),sp)[st:]
            rows.append((p,k,sp,{m:xc(S,R[m]) for m in R}))
# aggregate across files
agg={}
for p,k,sp,c in rows: agg.setdefault((k,sp),[]).append(c)
res=[]
for key,cs in agg.items():
    mean={m:np.mean([c[m] for c in cs]) for m in cs[0]}
    res.append((min(abs(mean['v7']),abs(mean['v9'])) if np.sign(mean['v7'])==np.sign(mean['v9']) else 0, key, mean))
res.sort(key=lambda t:-t[0])
print('feature span | corr with v7 v9 | v5 v3 v2 demo')
for s,(k,sp),m in res[:25]:
    print(f'{k:9s} {sp:4d} | {m["v7"]:+.3f} {m["v9"]:+.3f} | {m["v5"]:+.3f} {m["v3"]:+.3f} {m["v2"]:+.3f} {m["demo"]:+.3f}')
