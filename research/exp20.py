import sys; sys.path.insert(0,'research')
from fast import *
from harness import load, nval
from util import rank, ewm, dm
from feat import mom
import numpy as np
def hedge(M,F1,lo,win,k,step=24):
    D=dm(F1); R=dm(M)[lo:].copy()
    for t0 in range(0,len(R),step):
        t=lo+t0; W=D[max(0,t-win+1):t+1]; w,v=np.linalg.eigh(np.cov(W.T)); B=v[:,::-1][:,:k]
        R[t0:t0+step]-=(R[t0:t0+step]@B)@B.T
    return R
res={}
for p in range(1,32):
    F,X,T,Dd=load(p); n=F.shape[1]; v=nval(n); lo=n-v-BURN
    for win in [360,720,2160]:
        for k in [5,8,11]:
            for m in [1,2,3]:
                R=hedge(mom(F[0],m),F[0],lo,win,k)
                S=ewm_np(rank(-R),96)[BURN:]; res.setdefault((win,k,m),[]).append(pnl(S,X[n-v:])[0])
    print(p,end=' ',flush=True)
print()
for kk,v in res.items(): r=np.concatenate(v); print(kk, round(r.mean()/r.std(),4))
