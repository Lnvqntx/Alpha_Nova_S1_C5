"""Val-window corr of each v10 sleeve (and v7/v9 pairwise) against cached refs."""
import sys, pickle; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np
from classeval import load_cls
from data_loader import load_period
from lib2 import ewm
V=pickle.load(open('cache/valwin.pkl','rb'))
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return float(((a*b).sum(1)[ok]/den[ok]).mean())
C=load_cls(sys.argv[1]); acc={}
for p,rec in V.items():
    d=load_period(f'{p:03d}'); F=d['features']; n=len(F); v=min(800,int(.2*n)); ntr=n-v
    cols=sorted(d['returns'].columns,key=lambda c:int(c.split('.')[-1]))
    Fc=F.copy(); m=C(); Z,zc=m._sleeves(Fc)
    order=[list(zc).index(c) for c in cols]
    for j,nm in enumerate(['lt','carry','rngflow']):
        z=ewm(Z[...,j],600)[ntr:][:,order]
        for r in ('v5','v7','v9','demo'): acc.setdefault(f'{nm}~{r}',[]).append(xc(z,rec[r]))
    acc.setdefault('v7~v9',[]).append(xc(rec['v7'],rec['v9']))
print({k:round(float(np.mean(v)),3) for k,v in acc.items()})
