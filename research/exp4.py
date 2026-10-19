import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
from model2 import getZ
import numpy as np
# Z columns: 0 rev36 1 rev36l36 2 rev108 3 rev252 4 rev504 5 -F5e24 6 F6 7 rev36/v 8 vol 9 rev*vol 10 rev*F6 11 F3-F4
def ev(w, span=72, burn=400):
    R=[];G=[];C=[]
    for p in range(1,32):
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n); Z=getZ(p)
        S=ewm(Z[n-v-burn:]@np.array(w),span)[burn:]
        r,g,c=pnl(S,X[n-v:]); R.append(r);G.append(g);C.append(c)
    r=np.concatenate(R);g=np.concatenate(G);c=np.concatenate(C)
    per=np.array([x.mean()/x.std() for x in R])
    return round(r.mean()/r.std(),4), round(g.mean()/g.std(),4), round(c.mean()/r.std(),4), round((per>0).mean(),2)
def W(**k):
    w=np.zeros(12); idx=dict(rev36=0,l36=1,rev108=2,rev252=3,rev504=4,F5=5,F6=6,revv=7,vol=8,rxv=9,rxf=10,hl=11)
    for a,b in k.items(): w[idx[a]]=b
    return w
for sp in [48,72,120,200]:
    print('rev36',sp, ev(W(rev36=1),sp))
for sp in [72,120]:
    print('rev36+rev108',sp, ev(W(rev36=1,rev108=1),sp))
    print('rev36+F5',sp, ev(W(rev36=1,F5=1),sp))
    print('rev36+.5F5',sp, ev(W(rev36=1,F5=.5),sp))
    print('revv',sp, ev(W(revv=1),sp))
    print('rev36+F6',sp, ev(W(rev36=1,F6=.5),sp))
    print('rev36+rev108+F5',sp, ev(W(rev36=1,rev108=1,F5=.7),sp))
