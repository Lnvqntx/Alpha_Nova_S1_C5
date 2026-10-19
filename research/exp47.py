import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import ewm_np, START, STEP, stats
import numpy as np
from scipy.optimize import nnls
Z=ff.Z; T=Z['T']; n=len(T)
signs={'F6e':-1,'F6':-1,'vol720':1,'vol':1,'beta':1,'f5':-1,'F3m4':-1,'h6_m1v':1,'h6_m2':1}
names=list(signs)
Xs=np.stack([ewm_np(signs[k]*Z[k].astype(np.float64),336) for k in names],-1)
def wf(names_idx, sub=4):
    out=np.zeros(T.shape); W=[]
    for s in range(START,n,STEP):
        A=Xs[600:s:sub][...,names_idx].reshape(-1,len(names_idx)); y=T[600:s:sub].reshape(-1)
        ok=np.isfinite(y); w,_=nnls(A[ok],y[ok]); W.append(w)
        out[s:s+STEP]=Xs[s:s+STEP][...,names_idx]@w
    return out-out.mean(1,keepdims=True), np.array(W)
for sel in [[0,2,4],[0,1,2,3,4],[0,1,2,3,4,5,6],list(range(len(names)))]:
    S,W=wf(sel); print([names[i] for i in sel], *stats(S), 'w_last', np.round(W[-1]/max(W[-1].sum(),1e-12),2), flush=True)
