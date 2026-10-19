import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
F,X,T,D=load(31); n=F.shape[1]
cs=np.vstack([np.zeros((1,20)),np.cumsum(X,0)]); idx=np.arange(n)
def fw(h): return cs[np.minimum(idx+1+h,n)]-cs[np.minimum(idx+1,n)]
S=ewm(rank(-F[0]),72)
blk=6000
print('rows  ', 'h=1 h=6 h=24 h=120 T')
for s in range(600,n-200,blk):
    sl=slice(s,min(n-130,s+blk))
    print(s, [round(np.nanmean(xsc_series(S[sl],fw(h)[sl])),4) for h in [1,6,24,120]], round(np.nanmean(xsc_series(S[sl],T[sl])),4))
