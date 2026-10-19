import sys; sys.path.insert(0,'research')
from harness import load, pnl
from util import rank, ewm, dm
import numpy as np
F,X,T,D=load(31); n=F.shape[1]
def stats(sl):
    f1=F[0][sl]; d=dm(f1)
    C=np.corrcoef(f1.T); avgc=(C.sum()-20)/380
    w=np.linalg.eigvalsh(np.cov(d.T))[::-1]
    Xd=dm(X[sl]); 
    return [round(x,4) for x in [d.std(), f1.mean(1).std(), avgc, w[0]/w.sum(), w[:5].sum()/w.sum(), np.abs(F[5][sl]).mean()*1e4, np.median(np.abs(F[4][sl])), Xd.std()*100, np.corrcoef(dm(X[sl]).ravel(), dm(np.diff(F[0],axis=0,prepend=F[0][:1])[sl]).ravel())[0,1]]]
print('xsdisp mktvol avgcorr pc1share pc5share |F6| medF5 Xdisp corr(X,dF1)')
for s in range(1000,n,5000): print(s, stats(slice(s,min(n,s+5000))))
