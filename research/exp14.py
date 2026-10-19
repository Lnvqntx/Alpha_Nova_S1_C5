import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
res={k:[] for k in range(6)}
for p in range(1,32):
    F,X,T,D=load(p); n=F.shape[1]; S=ewm(rank(-F[0]),72)
    for k in range(6):
        sl=slice(n-800*(k+1), n-800*k)
        res[k].append(pnl(S[sl],X[sl])[0])
for k in range(6):
    r=np.concatenate(res[k]); print('block from end',k, round(r.mean()/r.std(),4))
