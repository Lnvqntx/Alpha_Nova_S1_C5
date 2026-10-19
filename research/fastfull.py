"""Fast full-history research on cache/fb_{per}.npz.
sig_fixed(w): fixed weights; sig_wf(names): monthly walk-forward ridge on target with expanding window."""
import sys; sys.path.insert(0,'research')
import numpy as np
from harness import pnl
START=17000; STEP=744
Z=None
def load(per=31):
    global Z; Z=np.load(f'cache/fb_{per:03d}.npz'); return Z
def ewm_np(A,span):
    a=2/(span+1); out=np.empty_like(A); s=np.zeros(A.shape[1]); w=0.0
    for t in range(len(A)): s=(1-a)*s+a*A[t]; w=(1-a)*w+a; out[t]=s/w
    return out
def stats(S, start=START):
    X=Z['X']; r,g,c=pnl(S[start:],X[start:])
    th=[x.mean()/x.std() for x in np.array_split(r,3)]
    return round(r.mean()/r.std(),4), round(g.mean()/g.std(),4), [round(x,4) for x in th]
def fixed(w, span=96):
    S=sum(c*Z[k].astype(np.float64) for k,c in w.items()); S=ewm_np(S,span); return S-S.mean(1,keepdims=True)
def wf_ridge(names, span=96, lam=1.0, start=START, step=STEP, halflife=None, fit_smoothed=True):
    """walk-forward: at each month start s, fit ridge of T on (smoothed) features over rows [600,s), predict month."""
    Xf=np.stack([Z[k].astype(np.float64) for k in names],-1); T=Z['T']
    Xs=np.stack([ewm_np(Xf[...,j],span) for j in range(Xf.shape[-1])],-1) if fit_smoothed else Xf
    n=len(T); out=np.zeros(T.shape); W=[]
    for s in range(start,n,step):
        A=Xs[600:s].reshape(-1,len(names)); y=T[600:s].reshape(-1)
        if halflife:
            tw=np.repeat(0.5**((s-1-np.arange(600,s))/halflife),T.shape[1]); A=A*np.sqrt(tw)[:,None]; y=y*np.sqrt(tw)
        w=np.linalg.solve(A.T@A+lam*len(y)*1e-3*np.eye(len(names)),A.T@y); W.append(w)
        out[s:s+step]=Xs[s:s+step]@w
    out=out-out.mean(1,keepdims=True); return out, np.array(W)
