import sys; sys.path.insert(0,'research')
import numpy as np
from lib2 import build, ewm
from harness import load, pnl
from ev2 import sig, sharpe, KEYS
res={}
for p in [31,16]:
    F,X,T,D=load(p); n=F.shape[1]; ntr=n-800
    o=build(F[:, :ntr], 0)
    for k,a in o.items():
        S=ewm(a,96); S=S-S.mean(1,keepdims=True); r,g,c=pnl(S[600:],X[600:ntr])
        res.setdefault(k,[]).append(g.mean()/g.std())
    print('done',p,flush=True)
print(f'{"comp":10s} insample_gross(p31,p16)  val_net')
for k in KEYS:
    if k in res: print(f'{k:10s} {res[k][0]:+.4f} {res[k][1]:+.4f}  {sharpe(sig({k:1})):+.4f}',flush=True)
