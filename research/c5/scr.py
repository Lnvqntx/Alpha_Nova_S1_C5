"""Screen a dict of signal fns: long-history IC/Sharpe on 4 files (smoothing spans) + val novelty vs refs."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
from lib import rk, dm, ewm
from lazy import Lazy
from harness import pnl
import nov
FILES=[31,16,24,8]
def csc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>1e-12
    return np.where(ok,(a*b).sum(1)/np.where(ok,den,1),np.nan)
_D={}
def data(p, extra):
    key=(p,extra.__name__ if extra else None)
    if key not in _D:
        z=np.load(f'cache/{p:03d}.npz'); _D[key]=(Lazy(z['F']),np.nan_to_num(z['X']),z['T'])
    return _D[key]
def edge(fn, extra=None, sp=1):
    ic=[];sh=[];gr=[]
    for p in FILES:
        L,X,T=data(p,extra); n=len(T); st=max(4000,n-33332); S=ewm(np.nan_to_num(fn(L)),sp)
        ic.append(np.nanmean(csc(S[st:n-130],T[st:n-130]))); r,g,c=pnl(S[st:],X[st:]); sh.append(r.mean()/r.std()); gr.append(g.mean()/g.std())
    return ic,sh,gr
def screen(C, extra=None, sp=1, novelty=True):
    rows=[]
    for k,f in C.items():
        ic,sh,gr=edge(f,extra,sp); row=dict(sig=k,ic=round(np.mean(ic),4),sh=round(np.mean(sh),4),shmin=round(min(sh),4),gross=round(np.mean(gr),4),
            shf=' '.join(f'{x:+.3f}' for x in sh))
        if novelty:
            g=lambda L,f=f: ewm(np.nan_to_num(f(L)),sp)
            gf,vs,o=nov.report(g); row['val']=round(vs,4); row['minref']=min(o.values()); row['near']=min(o,key=o.get)
            import crowd5; nn=crowd5.near(gf,crowd5.load(),2); row['crowd']=nn[0][1]; row['cnear']=nn[0][0]+' / '+nn[1][0]+' '+str(nn[1][1])
        rows.append(row); print(pd.DataFrame([row]).to_string(index=False,header=len(rows)==1),flush=True)
    return pd.DataFrame(rows)
