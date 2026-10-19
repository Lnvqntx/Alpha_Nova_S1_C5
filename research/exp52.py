import sys; sys.path.insert(0,'research')
import numpy as np, fastfull as ff
from harness import load, pnl
from blend import make
for per in [16,24,31]:
    Z=np.load(f'cache/fb_{per:03d}.npz'); F,X,T,D=load(per); n=len(X); st=max(6000,n-34000)
    for nm,kw in [('blend',dict(wh=1,wr=1.0)),('carry only',dict(wh=0,wr=0)),('rev only',dict(wh=0,wr=1e6))]:
        S=make(Z,F,span=336,**kw); r,g,c=pnl(S[st:],X[st:])
        th=[round(x.mean()/x.std(),4) for x in np.array_split(r,3)]
        print(per, f'{nm:11s} rows {st}-{n}', round(r.mean()/r.std(),4), th, flush=True)
