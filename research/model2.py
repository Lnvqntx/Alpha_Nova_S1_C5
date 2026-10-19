import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
from model1 import feats
import numpy as np, os
def getZ(p):
    fn=f'cache/Z1_{p:03d}.npy'
    if os.path.exists(fn): return np.load(fn)
    F,X,T,D=load(p); Z=feats(F); np.save(fn,Z); return Z
def run(L=4000, lam=1.0, span=72, sel=None, halflife=None):
    R=[]
    for p in range(1,32):
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n); Z=getZ(p)
        if sel is not None: Z=Z[...,sel]
        lo=max(600,n-v-L); tr=slice(lo,n-v)
        A=Z[tr]; y=T[tr]
        w_t=np.ones(A.shape[0]) if halflife is None else 0.5**((A.shape[0]-1-np.arange(A.shape[0]))/halflife)
        Aw=A*np.sqrt(w_t)[:,None,None]; yw=y*np.sqrt(w_t)[:,None]
        Af=Aw.reshape(-1,A.shape[-1]); yf=yw.reshape(-1)
        w=np.linalg.solve(Af.T@Af+lam*len(Af)*1e-2*np.eye(Af.shape[1]),Af.T@yf)
        S=ewm(Z[n-v-400:]@w,span)[400:]
        R.append(pnl(S,X[n-v:])[0])
    r=np.concatenate(R); return r.mean()/r.std()
if __name__=='__main__':
    for p in range(1,32): getZ(p)
    for L in [1500,3000,6000,12000,50000]:
        print(L, [round(run(L=L,lam=lam),4) for lam in [0.1,1,10]], flush=True)
