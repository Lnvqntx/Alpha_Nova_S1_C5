import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
def slog(a): return np.sign(a)*np.log1p(np.abs(a))
def base(F): return rank(-F[0])+rank(-mom(F[0],3))+0.5*rank(-ewm(slog(F[4]),24))
def band(S,th):
    P=np.zeros_like(S); p=S[0].copy()
    for t in range(len(S)):
        d=S[t]-p; m=np.abs(d)>th; p=np.where(m, S[t]-np.sign(d)*th, p); P[t]=p
    return P
def xsdisp(F,sp=168):
    d=np.diff(F[0],axis=0,prepend=F[0][:1]); d=dm(d); return np.sqrt(ewm((d*d).mean(1,keepdims=True),sp))
tests={
 'ewm72':lambda F: ewm(base(F),72),
 'ewm120':lambda F: ewm(base(F),120),
 'ewm36x2':lambda F: ewm(ewm(base(F),36),36),
 'ewm60x2':lambda F: ewm(ewm(base(F),60),60),
 'ewm24 band.3':lambda F: band(ewm(base(F),24),0.3),
 'ewm24 band.6':lambda F: band(ewm(base(F),24),0.6),
 'ewm48 band.4':lambda F: band(ewm(base(F),48),0.4),
 'ewm72 /disp168':lambda F: ewm(base(F),72)/xsdisp(F,168),
 'ewm72 /disp24':lambda F: ewm(base(F),72)/xsdisp(F,24),
 'ewm72 /disp720':lambda F: ewm(base(F),72)/xsdisp(F,720),
}
if __name__=="__main__":
 for k,f in tests.items(): print(f'{k:16s}', fmt(evaluate(f)), flush=True)
