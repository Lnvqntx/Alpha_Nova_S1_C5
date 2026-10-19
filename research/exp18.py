import sys; sys.path.insert(0,'research')
from fast import *
from harness import load, nval
from util import rank, ewm
import numpy as np
fastf=[]
for p in range(1,32):
    F,X,T,D=load(p); n=F.shape[1]; v=nval(n); sl=slice(n-v-BURN,n)
    d1=np.diff(F[0],axis=0,prepend=F[0][:1])
    fastf.append({'r1':rank(-d1[sl]),'r1e3':rank(-ewm(d1,3)[sl]),'r1e6':rank(-ewm(d1,6)[sl]),'f12':rank(-(F[0]-np.roll(F[0],12,0))[sl])})
core=W(rev72=1.0,rev36v=0.5,F6e=0.5)
def sc(lam,key,span=96):
    R=[]
    for i in range(31):
        S=ewm_np(Zs[i]@core,span)
        S=S+lam*fastf[i][key]
        R.append(pnl(S[BURN:],Xs[i])[0])
    r=np.concatenate(R); return round(r.mean()/r.std(),4)
print('base',sc(0,'r1'))
for key in ['r1','r1e3','r1e6','f12']:
    print(key,[(lam,sc(lam,key)) for lam in [0.02,0.05,0.1,0.2]],flush=True)
