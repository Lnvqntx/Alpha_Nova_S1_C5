"""Estimate max |corr| of a submission's walk-forward predictions with a family of plain-reversal
signals (the type that blocked v2), and with v2 itself. Mirrors runner: train on n-v rows, predict val."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
def rank(a):
    r=pd.DataFrame(np.nan_to_num(a)).rank(axis=1).values-1; return (r-9.5)/9.5
def ewm(a,s): return pd.DataFrame(a).ewm(span=s,min_periods=1).mean().values
def lag(a,l):
    o=np.zeros_like(a); o[l:]=a[:len(a)-l]; return o
def fam(F1):
    d1=np.diff(F1,axis=0,prepend=F1[:1]); vol=np.sqrt(ewm(d1*d1,168)).clip(1e-8)
    base={'r36':-F1,'r72':-(F1+lag(F1,36)),'r108':-(F1+lag(F1,36)+lag(F1,72)),'r36v':-F1/vol}
    return {(k,sp):ewm(rank(a),sp) for k,a in base.items() for sp in (24,72,168)}
def xc(a,b):
    a=a-a.mean(1,keepdims=True); b=b-b.mean(1,keepdims=True); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0
    return float(((a*b).sum(1)[ok]/den[ok]).mean())
def run(path, params, ref=None, periods=range(1,32,3)):
    C=load_cls(path); acc={}; accref=[]
    R=load_cls(ref) if ref else None
    for p in periods:
        d=load_period(f'{p:03d}'); F=d['features']; n=len(F); v=min(800,int(.2*n)); ntr=n-v
        m=C()
        for k,val in params.items(): setattr(m,k,val)
        m.generate_features(F); m.train(F.iloc[:ntr], d['target'].iloc[:ntr]); P=m.predict(F.iloc[ntr:])
        cols=list(P.columns); F1=F['Feature.1'][cols].values
        for k,S in fam(F1).items(): acc.setdefault(k,[]).append(xc(P.values,S[ntr:]))
        if R:
            r=R()
            if hasattr(r,'generate_features'): r.generate_features(F)
            r.train(F.iloc[:ntr], d['target'].iloc[:ntr]); Q=r.predict(F.iloc[ntr:])[cols]
            accref.append(xc(P.values,Q.values))
    m={k:np.mean(v) for k,v in acc.items()}; kk=max(m,key=lambda x:abs(m[x]))
    return kk, round(m[kk],3), (round(np.mean(accref),3) if accref else None)
if __name__=='__main__':
    path=sys.argv[1]; grid=json.loads(sys.argv[2]); ref=sys.argv[3] if len(sys.argv)>3 else None
    for params in grid: print(params, run(path,params,ref), flush=True)
