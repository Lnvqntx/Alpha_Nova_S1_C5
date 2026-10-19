import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
def vol(F,sp=168):
    d=np.diff(F[0],axis=0,prepend=F[0][:1]); return np.sqrt(ewm(d*d,sp))
def feats(F):
    v=vol(F).clip(1e-6)
    L=[rank(-F[0]), rank(-lagged(F[0],36)), rank(-mom(F[0],3)), rank(-mom(F[0],7)), rank(-mom(F[0],14)),
       rank(-ewm(np.sign(F[4])*np.log1p(np.abs(F[4])),24)), rank(F[5]), rank(-F[0]/v), rank(v),
       rank(-F[0])*rank(v), rank(-F[0])*rank(F[5]), rank(F[2]-F[3])]
    return np.stack(L,-1)
def run(lam=1.0, span=72, names=None, periods=range(1,32), sel=None):
    R=[];W=[]
    for p in periods:
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n)
        Z=feats(F) if sel is None else feats(F)[...,sel]
        tr=slice(600,n-v)
        A=Z[tr].reshape(-1,Z.shape[-1]); y=T[tr].reshape(-1)
        w=np.linalg.solve(A.T@A+lam*len(A)*1e-3*np.eye(A.shape[1]),A.T@y); W.append(w)
        S=ewm(Z[n-v-400:]@w,span)[400:]   # allow smoothing burn-in from history
        R.append(pnl(S,X[n-v:])[0])
    r=np.concatenate(R); return r.mean()/r.std(), np.array(W)
if __name__=="__main__":
  for sp in [24,72,168]:
    sh,W=run(span=sp); print(sp, round(sh,4))
  print(W.mean(0).round(3)); print((W.std(0)).round(3))
