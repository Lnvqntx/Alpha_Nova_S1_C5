import sys; sys.path.insert(0,'research')
import numpy as np
from harness import pnl
BURN=800
L=[np.load(f'cache/lib2_{p:03d}.npz') for p in range(1,32)]
KEYS=[k for k in L[0].files if k not in ('X','T')]
def ewm_np(A,span):
    a=2/(span+1); out=np.empty_like(A); s=np.zeros(A.shape[1]); w=0.0
    for t in range(len(A)):
        s=(1-a)*s+a*A[t]; w=(1-a)*w+a; out[t]=s/w
    return out
def sig(w, span=96):
    out=[]
    for z in L:
        S=sum(c*z[k].astype(np.float64) for k,c in w.items())
        S=ewm_np(S,span)[BURN:]; out.append(S-S.mean(1,keepdims=True))
    return out
def sharpe(S, per=None):
    per=range(31) if per is None else per
    r=np.concatenate([pnl(S[i],L[i]['X'])[0] for i in per]); return r.mean()/r.std()
def corr(A,B):
    v=[]
    for a,b in zip(A,B):
        num=(a*b).sum(1); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; v.append((num[ok]/den[ok]).mean())
    return float(np.mean(v))
def V2():
    w={}
    for k in (4,6,8):
        w[f'm2_k{k}']=1/3; w[f'm3_k{k}']=1/3; w[f'm1v_k{k}']=0.5/3
    w['F6e']=0.5; return w
