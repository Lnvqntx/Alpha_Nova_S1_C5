import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
F,X,T,D=load(31); n=F.shape[1]
def blocks(S, blk=6000, sp=72):
    S=ewm(S,sp); out=[]
    for s in range(600,n,blk):
        sl=slice(s,min(n,s+blk)); r,g,c=pnl(S[sl],X[sl]); out.append(r.mean()/r.std())
    r,g,c=pnl(S[600:],X[600:]); return np.round(out,4), round(r.mean()/r.std(),4)
rho=xsc_series(lagged(F[0],36),F[0]); rho=np.nan_to_num(rho)
for k,S in {'rev36':rank(-F[0]),'rev108':rank(-mom(F[0],3)),'mom720':rank(mom(F[0],20))}.items(): print(k, *blocks(S))
for sp in [240,720,2000]:
    rb=ewm(rho[:,None],sp)  # causal regime estimate
    print('rho ewm',sp, np.round([rb[s:s+6000].mean() for s in range(600,n,6000)],3))
    print(' adaptive rev36', *blocks(rank(F[0])*rb))
    print(' adaptive sign rev36', *blocks(rank(F[0])*np.sign(rb)))
