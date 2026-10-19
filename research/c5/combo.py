import sys, numpy as np, pandas as pd; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
from lib import library, rk, dm, ewm
from harness import pnl
def csc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>1e-12
    return np.where(ok,(a*b).sum(1)/np.where(ok,den,1),np.nan)
files=[31,16,24,8]; LIB={}
for p in files:
    z=np.load(f'cache/{p:03d}.npz'); LIB[p]=(library(z['F']),np.nan_to_num(z['X']),z['T'])
def ev(fn, spans=(1,72,240)):
    out={}
    for p in files:
        L,X,T=LIB[p]; n=len(T); st=max(4000,n-33332); S0=fn(L)
        for sp in spans:
            S=ewm(S0,sp); out.setdefault(f'ic@{sp}',[]).append(np.nanmean(csc(S[st:n-130],T[st:n-130])))
            r,g,c=pnl(S[st:],X[st:]); out.setdefault(f'sh@{sp}',[]).append(r.mean()/r.std())
    return {k:(round(np.mean(v),4), [round(x,3) for x in v]) for k,v in out.items()}
C={
 'ac36': lambda L: rk(L['ac36_720']),
 'mom14': lambda L: rk(L['mom14']),
 'lo336': lambda L: rk(L['lo@336']),
 'negfund': lambda L: -rk(L['fund@1']),
 'negkurt': lambda L: -rk(L['kurt2000']),
 'combo5': lambda L: rk(L['ac36_720'])+rk(L['mom14'])+rk(L['lo@336'])-rk(L['fund@1'])-rk(L['kurt2000']),
 'combo3_nofund': lambda L: rk(L['ac36_720'])+rk(L['mom14'])-rk(L['kurt2000']),
}
for k,f in C.items(): print(k, ev(f), flush=True)
