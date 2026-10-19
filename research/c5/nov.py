"""Exact site-style global novelty on the 31 validation windows for library-based signals."""
import sys, numpy as np, pickle, os; sys.path.insert(0,'.'); sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
from city_tools import compute_gauge_fixed
from lib import dm
from lazy import Lazy
from harness import pnl
WARM=6000
REP={'occv2':56.38,'occT2':0,'occX2':0,'occT2X2':0,'occTBMKX':0,'v2':51.79,'v3':62.39,'v5':62.11,'v7':51.35,'v8':25.49,'v9':50.70,'v11':53.76,'v12':50.03,'v15':48.07}
_V=None; _G=None
import glob as _glob
EXTRA=[f[9:-4] for f in sorted(_glob.glob('cache/gf_cmp_*.npy'))]+['absf5_336','absf5_1000']
def val():
    global _V
    if _V is None:
        _V=[]
        for p in range(1,32):
            z=np.load(f'cache/{p:03d}.npz'); F,X=z['F'],np.nan_to_num(z['X']); n=X.shape[0]; nv=min(800,int(.2*n)); st=max(0,n-nv-WARM)
            _V.append(dict(L=Lazy(F[:,st:]),X=X[n-nv:],nv=nv,gm=np.load(f'data/train/gauge/{p:03d}.small.gauge.npy')))
    return _V
def refs():
    global _G
    if _G is None: _G={k:np.load(f'cache/gf_{k}.npy') for k in list(REP)+EXTRA if os.path.exists(f'cache/gf_{k}.npy')}
    return _G
def traj(fn):
    G=[];R=[]
    for w in val():
        S=dm(np.nan_to_num(fn(w['L'])))[-w['nv']:]
        G.append(compute_gauge_fixed(S[:len(w['gm'])],w['gm'][:len(S)])); R.append(pnl(S,w['X'])[0])
    r=np.concatenate(R); return np.concatenate(G), r.mean()/r.std()
def ang(a,b): return float(np.degrees(np.arccos(np.clip((a*b).sum(1).mean(),-1,1))))
def report(fn, extra=None):
    gf,vs=traj(fn); out={k:round(ang(gf,g),1) for k,g in refs().items()}
    if extra:
        for k,g in extra.items(): out[k]=round(ang(gf,g),1)
    return gf, vs, out
