import sys; sys.path.insert(0,'research')
from harness import load, nval, pnl
from util import rank, ewm, dm
from feat import mom, lagged
import numpy as np
BURN=500
def hedgeB(F1,lo,win=720,k=8,step=24):
    D=dm(F1); Bs=[]
    for t0 in range(lo,F1.shape[0],step):
        W=D[max(0,t0-win+1):t0+1]; w,v=np.linalg.eigh(np.cov(W.T)); Bs.append(v[:,::-1][:,:k])
    return Bs
def apply(M,Bs,lo,step=24):
    R=dm(M)[lo:].copy()
    for j,t0 in enumerate(range(0,len(R),step)):
        B=Bs[j]; R[t0:t0+step]-=(R[t0:t0+step]@B)@B.T
    return R
def comps(F,lo,win=720,k=8):
    Bs=hedgeB(F[0],lo,win,k)
    d1=np.diff(F[0],axis=0,prepend=F[0][:1]); v=np.sqrt(ewm(d1*d1,168)).clip(1e-6)
    return {
      'h36':rank(-apply(F[0],Bs,lo)),'h72':rank(-apply(mom(F[0],2),Bs,lo)),'h108':rank(-apply(mom(F[0],3),Bs,lo)),'h252':rank(-apply(mom(F[0],7),Bs,lo)),
      'h36v':rank(-apply(F[0]/v,Bs,lo)),
      'r72':rank(-mom(F[0],2)[lo:]),'r36':rank(-F[0][lo:]),'F6e':rank(ewm(F[5],72)[lo:]),'nF5':rank(-ewm(np.sign(F[4])*np.log1p(np.abs(F[4])),72)[lo:]),
      'mom1080':rank(mom(F[0],30)[lo:]),
    }
if __name__=='__main__':
    import pickle
    C=[];XX=[]
    for p in range(1,32):
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n); lo=n-v-BURN
        C.append({k:a.astype(np.float32) for k,a in comps(F,lo).items()}); XX.append(X[n-v:]); print(p,end=' ',flush=True)
    pickle.dump((C,XX),open('cache/comps.pkl','wb'))
