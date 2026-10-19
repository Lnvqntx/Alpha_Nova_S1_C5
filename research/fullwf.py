"""Full-history monthly walk-forward on the latest file: for each month block from `start`,
train on all rows before it, predict the block (with preceding history via generate_features),
concatenate PnL. Approximates the site's Test Score (long-history, steady-performance metric)."""
import sys, json, numpy as np, pandas as pd, time
sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
from evaluation import backtest
_D={}
def data(per='031'):
    if per not in _D: _D[per]=load_period(per)
    return _D[per]
def run(path, params=None, per='031', start=17000, step=744, retrain_every=1, verbose=False, save=None):
    C=load_cls(path); d=data(per); F,R,T=d['features'],d['returns'],d['target']; n=len(F)
    pn=[]; m=None; k=0
    for s in range(start, n, step):
        e=min(n,s+step)
        if m is None or k%retrain_every==0:
            m=C()
            for kk,v in (params or {}).items(): setattr(m,kk,v)
            if hasattr(m,'generate_features'): m.generate_features(F)
            m.train(F.iloc[:s], T.iloc[:s])
        P=m.predict(F.iloc[s:e]); r=backtest(P, R.iloc[s:e]); pn.append(r.values); k+=1
        if save is not None: save.append(P[sorted(P.columns,key=lambda c:int(c.split('.')[-1]))].values)
        if verbose: print(s, round(r.mean()/r.std(),4), flush=True)
    r=np.concatenate(pn); cs=np.cumsum(r)
    thirds=[ (lambda x: x.mean()/x.std())(x) for x in np.array_split(r,3)]
    return dict(sharpe=round(r.mean()/r.std(),4), thirds=[round(x,4) for x in thirds], months=len(pn))
if __name__=='__main__':
    path=sys.argv[1]; params=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
    kw=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
    t=time.time(); print(path, params, run(path, params, **kw), f'{time.time()-t:.0f}s', flush=True)
