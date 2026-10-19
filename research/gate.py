"""Rough overfitting-gate simulation: retrain on row-permuted training batch (features+returns permuted together,
target recomputed as xs-z-scored forward 120h sum, clipped +-5), compare in-sample result with real.
Metrics: in-sample Sharpe vs returns, and in-sample IC vs target, on the batch."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
from evaluation import backtest
path=sys.argv[1]; per=sys.argv[2] if len(sys.argv)>2 else '031'; N=int(sys.argv[3]) if len(sys.argv)>3 else 20
tail=int(sys.argv[4]) if len(sys.argv)>4 else 0
C=load_cls(path); d=load_period(per); n=len(d['features']); ntr=n-min(800,int(.2*n))
F=d['features'].iloc[:ntr]; R=d['returns'].iloc[:ntr]; T=d['target'].iloc[:ntr]
if tail: F,R,T=F.iloc[-tail:],R.iloc[-tail:],T.iloc[-tail:]
def mk_target(Rv):
    cs=np.vstack([np.zeros((1,Rv.shape[1])),np.cumsum(Rv,0)]); n=len(Rv); i=np.arange(n)
    fw=cs[np.minimum(i+121,n)]-cs[np.minimum(i+1,n)]
    z=(fw-fw.mean(1,keepdims=True))/(fw.std(1,keepdims=True)+1e-12); return np.clip(z,-5,5)
import os, json
PARAMS=json.loads(os.environ.get('PARAMS','{}'))
def ins(Fx,Rx,Tx):
    m=C()
    for k,v in PARAMS.items(): setattr(m,k,v)
    m.train(Fx,Tx); P=m.predict(Fx); r=backtest(P,Rx)
    Pl=P.shift(1).fillna(0).values; g=(Pl*Rx.values).sum(1); gs=g.mean()/g.std()
    a=P.values; b=Tx.values; a=a-a.mean(1,keepdims=True); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ic=np.nanmean(np.where(den>0,(a*b).sum(1)/np.where(den>0,den,1),np.nan))
    return r.mean()/r.std(), ic, gs
real=ins(F,R,T); print('real in-sample sharpe, ic, gross', np.round(real,4), flush=True)
rng=np.random.default_rng(1); nulls=[]
for k in range(N):
    p=rng.permutation(len(F))
    Fp=F.iloc[p].reset_index(drop=True); Rp=R.iloc[p].reset_index(drop=True)
    Tp=pd.DataFrame(mk_target(Rp.values),columns=R.columns)
    nulls.append(ins(Fp,Rp,Tp))
nulls=np.array(nulls)
print('null sharpe mean/sd', nulls[:,0].mean().round(4), nulls[:,0].std().round(4), 'p', ((nulls[:,0]>=real[0]).sum()+1)/(N+1))
print('null gross mean/sd', nulls[:,2].mean().round(4), nulls[:,2].std().round(4), 'p', ((nulls[:,2]>=real[2]).sum()+1)/(N+1), 'real gross', round(real[2],4))
print('null ic mean/sd', nulls[:,1].mean().round(4), nulls[:,1].std().round(4), 'p', ((nulls[:,1]>=real[1]).sum()+1)/(N+1))
