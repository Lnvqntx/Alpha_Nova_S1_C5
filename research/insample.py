"""Real in-sample gross/net Sharpe on a period's training batch (what the gate appears to score)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
from evaluation import backtest
def insample(path, params, per='031'):
    C=load_cls(path); d=load_period(per); n=len(d['features']); ntr=n-min(800,int(.2*n))
    F=d['features'].iloc[:ntr]; R=d['returns'].iloc[:ntr]; T=d['target'].iloc[:ntr]
    m=C()
    for k,v in params.items(): setattr(m,k,v)
    m.train(F,T); P=m.predict(F)
    r=backtest(P,R); Pl=P.shift(1).fillna(0); g=(Pl*R[P.columns]).sum(1)
    return round(g.mean()/g.std(),4), round(r.mean()/r.std(),4)
if __name__=='__main__':
    path=sys.argv[1]; grid=json.loads(sys.argv[2])
    for params in grid:
        print(params, 'p31', insample(path,params,'031'), 'p16', insample(path,params,'016'), flush=True)
