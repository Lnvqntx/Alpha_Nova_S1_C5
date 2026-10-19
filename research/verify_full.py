"""Full verification of a submission: full-history Sharpe per file + max |corr| vs cached blockers (v5, demo, plain, carry)."""
import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np
from fullwf import run
from fastfull import ewm_np
path=sys.argv[1]; params=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
files=sys.argv[3].split(',') if len(sys.argv)>3 else ['031','016','008','024']
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return float(((a*b).sum(1)[ok]/den[ok]).mean())
shs=[]; worst={}
for p in files:
    n=len(np.load(f'cache/{p}.npz')['X']); st=max(6000,n-34000)
    sv=[]; r=run(path,params,per=p,start=st,retrain_every=3,save=sv); P=np.concatenate(sv); shs.append(r['sharpe'])
    Z=np.load(f'cache/fb_{p}.npz'); g=lambda k,sp: ewm_np(Z[k].astype(float),sp)[st:]
    bl={'v5':np.load(f'cache/ref_v5_{p}.npy'),'demo':np.load(f'cache/ref_demo_{p}.npy'),
        'carry':-.5*g('F6',336)-.75*g('F6z',336)+.25*g('beta',336)+.5*g('vol',336)}
    for k in ('r_m1','r_m1v','r_m2'):
        for sp in (72,168): bl[f'plain']=g(k,sp); worst['plain']=max(worst.get('plain',0),abs(xc(P,bl['plain'])))
    import os
    for k in ('v7','v9','v2','v3'):
        f=f'cache/ref_{k}_{p}.npy'
        if os.path.exists(f):
            R_=np.load(f)
            if R_.shape==P.shape: bl[k]=R_
    for k in bl:
        if k!='plain': worst[k]=max(worst.get(k,0),abs(xc(P,bl[k])))
    print(p, r, flush=True)
print('SUMMARY', path, params, 'sharpe', shs, 'mean', round(float(np.mean(shs)),4), 'max|corr|', {k:round(v,3) for k,v in worst.items()}, flush=True)
