import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
from model1 import feats
import numpy as np
F,X,T,D=load(31); Z=feats(F); n=F.shape[1]
names='rev36 rev36l36 rev108 rev252 rev504 -F5 F6 rev36/v vol rev*vol rev*F6 F3-F4'.split()
blk=4380  # ~6 months
print('block', ' '.join(f'{x:>8s}' for x in names))
for s in range(600,n,blk):
    sl=slice(s,min(n-130,s+blk)); 
    ics=[np.nanmean(xsc_series(Z[sl,:,k],T[sl])) for k in range(Z.shape[-1])]
    print(f'{s:6d}', ' '.join(f'{x:+8.4f}' for x in ics))
