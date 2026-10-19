"""Precompute a bank of candidate fixed features for the val rows (+burn-in) of every period."""
import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
BURN=500
def slog(a): return np.sign(a)*np.log1p(np.abs(a))
def d1(F): return np.diff(F[0],axis=0,prepend=F[0][:1])
def bank(F):
    v168=np.sqrt(ewm(d1(F)**2,168)).clip(1e-6); v24=np.sqrt(ewm(d1(F)**2,24)).clip(1e-6)
    f5=slog(F[4])
    B={
     'rev36':-F[0],'rev36_l12':-lagged(F[0],12),'rev36_l36':-lagged(F[0],36),'rev72':-mom(F[0],2),'rev108':-mom(F[0],3),'rev252':-mom(F[0],7),'rev504':-mom(F[0],14),'mom1080':mom(F[0],30),
     'rev36v':-F[0]/v168,'rev108v':-mom(F[0],3)/v168,
     'F2':-F[1],'F3':-F[2],'F4':-F[3],'F3m4':F[2]-F[3],'F1m3':F[0]-F[2],'F1m4':F[0]-F[3],'F2m3':F[1]-F[2],
     'nF5e24':-ewm(f5,24),'nF5e72':-ewm(f5,72),'absF5':ewm(np.abs(f5),72),'nF5e6':-ewm(f5,6),
     'F6':F[5],'F6e':ewm(F[5],72),'dF6':F[5]-lagged(F[5],168),
     'vol':v168,'volratio':v24/v168,'nvol':-np.sqrt(ewm(d1(F)**2,720)),
     'revxvol':-rank(F[0])*rank(v168),'revxF5':-rank(F[0])*rank(ewm(np.abs(f5),24)),'revxF6':-rank(F[0])*rank(F[5]),
    }
    return B
if __name__=='__main__':
    for p in range(1,32):
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n)
        B=bank(F); names=list(B)
        Z=np.stack([rank(B[k][n-v-BURN:]) for k in names],-1).astype(np.float32)
        np.savez(f'cache/bank_{p:03d}.npz',Z=Z,X=X[n-v:],T=T[n-v:],names=np.array(names))
        print(p,flush=True)
