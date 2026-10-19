import numpy as np, sys
sys.path.insert(0,'research')
from util import dm
def load(p): z=np.load(f'cache/{p:03d}.npz'); return z['F'],z['X'],z['T'],z['D']
def nval(n): return min(800,int(0.2*n))
def pnl(P,X,c=0.0005):
    P=dm(np.nan_to_num(P)); Pl=np.vstack([np.zeros((1,P.shape[1])),P[:-1]])
    g=(Pl*X).sum(1); Pl2=np.vstack([np.zeros((1,P.shape[1])),Pl[:-1]])
    to=np.abs(Pl-Pl2).sum(1); r=g-c*to; r[0]=0; return r,g,c*to
def evaluate(sigfn, periods=range(1,32), hist=True, verbose=False):
    """sigfn(F_frame)->(T,N) signal for the frame (causal). hist=True: frame = full file, take last nval rows; else frame=val rows only"""
    R=[];G=[];C=[];ICs=[]
    for p in periods:
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n)
        if hist: S=sigfn(F)[n-v:]
        else: S=sigfn(F[:,n-v:])
        r,g,c=pnl(S,X[n-v:]); R.append(r);G.append(g);C.append(c)
        a=dm(S);b=dm(T[n-v:]); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0
        ICs.append(np.mean((a*b).sum(1)[ok]/den[ok]))
        if verbose: print(p, round(r.mean()/r.std(),4))
    r=np.concatenate(R);g=np.concatenate(G);c=np.concatenate(C)
    per=[x.mean()/x.std() for x in R]
    return dict(sh=r.mean()/r.std(), gross=g.mean()/g.std(), cost=c.mean()/r.std(), ic=np.mean(ICs), pos=np.mean(np.array(per)>0))
def fmt(d): return ' '.join(f'{k}={v:+.4f}' for k,v in d.items())

import pandas as _pd
_DB=None
def cities():
    global _DB
    if _DB is None:
        db=_pd.read_parquet('signal_db/signal_cities_ambient_coords.parquet')
        C=db[[f'city_dim_{i}' for i in range(19)]].values; C=C/np.linalg.norm(C,axis=1,keepdims=True)
        _DB=(db['predictor_id'].values,C)
    return _DB
def gauge(p): return np.load(f'data/train/gauge/{p:03d}.small.gauge.npy')
def gf_of(S,p):
    g=gauge(p); S=dm(np.nan_to_num(S))[-g.shape[0]:]
    raw=np.einsum('tij,tj->ti',g,S); nr=np.linalg.norm(raw,axis=1,keepdims=True)
    return np.where(nr>1e-12, raw/np.where(nr>0,nr,1),0)
def evaluate_city(sigfn, periods=range(1,32), hist=True):
    GF=[]; R=[]
    for p in periods:
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n)
        S=sigfn(F)[n-v:] if hist else sigfn(F[:,n-v:])
        GF.append(gf_of(S,p)); R.append(pnl(S,X[n-v:])[0])
    gf=np.concatenate(GF); B=gf.mean(0); city=B/np.linalg.norm(B)
    ids,C=cities(); ang=np.degrees(np.arccos(np.clip(C@city,-1,1)))
    o=np.argsort(ang)
    r=np.concatenate(R)
    return dict(sh=r.mean()/r.std(), ic=gf[:,0].mean(), conc=np.linalg.norm(B), novelty=ang[o[0]]), ids[o[:3]], ang[o[:3]], gf, r
