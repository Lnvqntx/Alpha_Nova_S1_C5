import numpy as np
from util import dm
def rolling_eig(F1, win=1440, step=24, start=None):
    """For each block of `step` rows, eigvecs of cov of xs-demeaned F1 (36h returns) over the past `win` rows (causal, ending at block start-1... uses rows < t0 inclusive)."""
    T,N=F1.shape; D=dm(F1); out={}
    for t0 in range(0,T,step):
        lo=max(0,t0-win+1); W=D[lo:t0+1]
        if len(W)<50: out[t0]=None; continue
        C=np.cov(W.T); w,v=np.linalg.eigh(C); out[t0]=v[:,::-1]
    return out
def resid(V, eig, k, step=24):
    R=dm(V).copy()
    for t0,v in eig.items():
        if v is None or k==0: continue
        B=v[:,:k]; sl=slice(t0,t0+step)
        R[sl]=R[sl]-(R[sl]@B)@B.T
    return R
