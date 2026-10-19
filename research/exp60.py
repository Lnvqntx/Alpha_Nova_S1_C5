"""v8 dose sweep: full-history Sharpe on several files + correlation with known blockers."""
import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np
from fullwf import run
from fastfull import ewm_np
FILES=['031','016','008']
def st_of(p): return max(6000,len(np.load(f'cache/{p}.npz')['X'])-34000)
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return float(((a*b).sum(1)[ok]/den[ok]).mean())
# reference predictions: v7 (collision proxy) per file
REF={}
for p in FILES:
    sv=[]; run('submissions/steady_multi_v7.py',{},per=p,start=st_of(p),retrain_every=3,save=sv); REF[('v7',p)]=np.concatenate(sv)
    Z=np.load(f'cache/fb_{p}.npz'); s=st_of(p)
    REF[('plain',p)]=[ewm_np(Z[k].astype(float),sp)[s:] for k in ('r_m1','r_m1v','r_m2') for sp in (72,168)]
    try: REF[('demo',p)]=np.load(f'cache/demo_pred_{p}.npy')[s:]
    except Exception: pass
    print('ref',p,flush=True)
grid=[{'lam':0.6,'a_carry':0.1,'a_mom':0.2}]
for g in grid:
    shs=[];cv7=[];cpl=[];cdm=[]
    for p in FILES:
        sv=[]; r=run('submissions/idio_plus_v8.py',g,per=p,start=st_of(p),retrain_every=3,save=sv); P=np.concatenate(sv)
        shs.append(r['sharpe']); cv7.append(xc(P,REF[('v7',p)])); cpl.append(max(abs(xc(P,q)) for q in REF[('plain',p)]))
        if ('demo',p) in REF: cdm.append(xc(P,REF[('demo',p)]))
    print(json.dumps(g), 'sharpe', shs, 'mean', round(float(np.mean(shs)),4), '| corr v7', round(max(cv7),3), 'plain', round(max(cpl),3), 'demo', round(max(cdm),3) if cdm else None, flush=True)
