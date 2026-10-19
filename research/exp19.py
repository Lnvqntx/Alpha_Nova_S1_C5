import sys; sys.path.insert(0,'research')
from fast import *
from harness import load, nval
from util import rank, ewm, dm
from feat import mom
import numpy as np
def eigs(F1, win, t_idx):
    D=dm(F1); out=[]
    for t in t_idx:
        W=D[max(0,t-win+1):t+1]; w,v=np.linalg.eigh(np.cov(W.T)); out.append(v[:,::-1])
    return out
res={}
for p in range(1,32):
    F,X,T,Dd=load(p); n=F.shape[1]; v=nval(n); lo=n-v-BURN
    m=dm(mom(F[0],2))[lo:]
    E=eigs(F[0],720,range(lo,n,24))
    for k in [0,1,2,3,5]:
        R=m.copy()
        for j,t0 in enumerate(range(0,len(R),24)):
            B=E[j][:,:k]; R[t0:t0+24]-= (R[t0:t0+24]@B)@B.T
        S=ewm_np(rank(-R),96)[BURN:]; res.setdefault(k,[]).append(pnl(S,X[n-v:])[0])
for k,v in res.items(): r=np.concatenate(v); print(k, round(r.mean()/r.std(),4))
