import sys; sys.path.insert(0,'research')
from harness import *; from util import *
import numpy as np
L={p:load(p) for p in range(1,32)}
def blockpnl(p, end_row, S_cache={}):
    F,X,T,D=L[p]
    if p not in S_cache: S_cache[p]=ewm(rank(-F[0]),72)
    S=S_cache[p]; sl=slice(end_row-744,end_row); return pnl(S[sl],X[sl])[0]
lens={p:L[p][0].shape[1] for p in L}
a=[];b=[];c=[]
for p in range(1,31):
    e=lens[p]   # calendar end of period p's file
    a.append(blockpnl(p,e)); b.append(blockpnl(p+1,e)); c.append(blockpnl(31,e))
for nm,x in [('own file (end)',a),('next file',b),('file 031',c)]:
    r=np.concatenate(x); print(nm, round(r.mean()/r.std(),4))
# also: are features identical in calendar overlap? compare sorted values
F1,_,_,_=L[30]; F2,_,_,_=L[31]
e=lens[30]
print('F1 sorted row diff last rows', np.abs(np.sort(F1[0][e-5:e],1)-np.sort(F2[0][e-5:e],1)).max(), np.abs(np.sort(F1[0][e-800:e-795],1)-np.sort(F2[0][e-800:e-795],1)).max())
print('X sorted row diff', np.abs(np.sort(L[30][1][e-5:e],1)-np.sort(L[31][1][e-5:e],1)).max())
