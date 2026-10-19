import sys; sys.path.insert(0,'research')
import numpy as np
from util import dm
from harness import pnl
BURN=500
_B=[np.load(f'cache/bank_{p:03d}.npz') for p in range(1,32)]
Zs=[b['Z'].astype(np.float64) for b in _B]; Xs=[b['X'] for b in _B]; NAMES=list(_B[0]['names'])
def ewm_np(A,span):
    a=2/(span+1); out=np.empty_like(A); s=A[0]*0
    for t in range(len(A)): s=(1-a)*s+a*A[t]; out[t]=s
    return out
def score(w, span=96, periods=None, scale=None):
    periods=range(31) if periods is None else periods
    R=[];G=[];C=[]
    for i in periods:
        S=ewm_np(Zs[i]@w,span)[BURN:]
        if scale=='l1': S=dm(S); S=S/(np.abs(S).sum(1,keepdims=True)+1e-12)
        r,g,c=pnl(S,Xs[i]); R.append(r);G.append(g);C.append(c)
    r=np.concatenate(R); g=np.concatenate(G); c=np.concatenate(C)
    return r.mean()/r.std(), g.mean()/g.std(), c.mean()/r.std()
def W(**k):
    w=np.zeros(len(NAMES))
    for a,b in k.items(): w[NAMES.index(a)]=b
    return w
