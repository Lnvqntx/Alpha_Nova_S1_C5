import sys; sys.path.insert(0,'research')
from harness import load, pnl
from util import rank, ewm, dm
from bank import bank
from fast import NAMES, Zs, Xs, ewm_np, BURN
import numpy as np
F,X,T,D=load(31); n=F.shape[1]; ntr=n-800
B=bank(F)
print(f'{"name":10s} insample_gross insample_net | val_gross val_net')
for i,k in enumerate(NAMES):
    S=ewm(rank(B[k][:ntr]),96)[600:]; r,g,c=pnl(S,X[600:ntr])
    R=[];G=[]
    for j in range(31):
        Sv=ewm_np(Zs[j][...,i],96)[BURN:]; rr,gg,cc=pnl(Sv,Xs[j]); R.append(rr);G.append(gg)
    rv=np.concatenate(R); gv=np.concatenate(G)
    print(f'{k:10s} {g.mean()/g.std():+.4f} {r.mean()/r.std():+.4f} | {gv.mean()/gv.std():+.4f} {rv.mean()/rv.std():+.4f}', flush=True)
