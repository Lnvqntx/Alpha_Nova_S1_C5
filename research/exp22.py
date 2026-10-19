import sys; sys.path.insert(0,'research')
from harness import load, pnl
from util import rank, ewm, dm
from feat import mom
from cand import hedgeB, apply
import numpy as np
F,X,T,D=load(31); n=F.shape[1]; lo=800
Bs=hedgeB(F[0],lo)
S=ewm(rank(-apply(mom(F[0],2),Bs,lo))+rank(-apply(mom(F[0],3),Bs,lo)),96)
Xl=X[lo:]
blk=6000
print('blocks', [round((lambda r: r.mean()/r.std())(pnl(S[s:s+blk],Xl[s:s+blk])[0]),4) for s in range(0,len(S),blk)])
r=pnl(S,Xl)[0]; print('full', round(r.mean()/r.std(),4))
