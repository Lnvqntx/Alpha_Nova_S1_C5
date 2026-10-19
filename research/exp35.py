import sys; sys.path.insert(0,'research')
import numpy as np, pandas as pd
from harness import load
from util import xsc_series
def rank(a):
    r=pd.DataFrame(np.nan_to_num(a)).rank(axis=1).values-1; return (r-9.5)/9.5
def ewm(a,s): return pd.DataFrame(a).ewm(span=s,min_periods=1).mean().values
res={}
for p in [10,20,31]:
    F,X,T,D=load(p); n=F.shape[1]; ntr=n-800
    f5=np.sign(F[4])*np.log1p(np.abs(F[4]))
    feats={'F6':F[5],'F3m4':F[2]-F[3],'F1m3':F[0]-F[2],'F2m4':F[1]-F[3],'f5':f5,'F1m2':F[0]-F[1],'F1':F[0]}
    for k,a in feats.items():
        S=ewm(rank(a),96)
        res.setdefault(k,[]).append((np.nanmean(xsc_series(S[:ntr],T[:ntr])), np.nanmean(xsc_series(S[ntr:],T[ntr:]))))
for k,v in res.items(): print(f'{k:6s}', ' | '.join(f'in {a:+.4f} val {b:+.4f}' for a,b in v))
