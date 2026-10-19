import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
from pca import rolling_eig, resid
import numpy as np
F,X,T,D=load(31); F1=F[0]
d1=np.diff(F1,axis=0,prepend=F1[:1]); Y=X-lagged(X,36)
s=slice(5000,-100)
c=lambda a,b: round(np.corrcoef(dm(a)[s].ravel(),dm(b)[s].ravel())[0,1],4)
print('base',c(Y,d1))
for win in [360,720,1440,4320]:
    eig=rolling_eig(F1,win=win,step=24)
    print(win,[c(Y,resid(d1,eig,k)) for k in [1,2,3,4,5,8]],flush=True)
