import sys; sys.path.insert(0,'research')
from harness import load, nval, pnl
from util import rank, ewm, dm, xsc_series
from feat import mom
from cand import hedgeB, apply
from fast import ewm_np
import numpy as np
BURN=500
out={}
for p in range(1,32):
    F,X,T,D=load(p); n=F.shape[1]; v=nval(n); lo=n-v-BURN
    B6=hedgeB(F[0],lo,720,6); B12=hedgeB(F[0],lo,720,12); B3=hedgeB(F[0],lo,720,3)
    m2=mom(F[0],2); m3=mom(F[0],3)
    v1=ewm_np(rank(-apply(m2,B6,lo))+rank(-apply(m3,B6,lo)),96)[BURN:]
    cands={
      'v1core':v1,
      'k12':ewm_np(rank(-apply(m2,B12,lo))+rank(-apply(m3,B12,lo)),96)[BURN:],
      'factorpart':ewm_np(rank(-(dm(m2)[lo:]-apply(m2,B6,lo))),96)[BURN:],
      'k3-k12 band':ewm_np(rank(-(apply(m2,B3,lo)-apply(m2,B12,lo))),96)[BURN:],
      'k12_252':ewm_np(rank(-apply(mom(F[0],7),B12,lo)),96)[BURN:],
    }
    for k,S in cands.items():
        out.setdefault(k,[]).append((pnl(S,X[n-v:])[0], np.nanmean(xsc_series(S,v1))))
    print(p,end=' ',flush=True)
print()
for k,v in out.items():
    r=np.concatenate([a for a,_ in v]); print(f'{k:14s}', round(r.mean()/r.std(),4), 'corr w v1core', round(np.mean([c for _,c in v]),3))
