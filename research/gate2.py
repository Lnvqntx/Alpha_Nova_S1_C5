"""Gate simulator with several hypotheses.
mode 'perm'  : rows of features+returns permuted together, target recomputed (doc wording)
mode 'label' : features/returns fixed, target rows permuted (label shuffle)
Metrics on the full training batch, in-sample: net Sharpe, gross Sharpe, IC; also on the last 2000 rows."""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
from evaluation import backtest
path, mode = sys.argv[1], sys.argv[2]; N=int(sys.argv[3]); per=sys.argv[4] if len(sys.argv)>4 else '031'
PARAMS=json.loads(os.environ.get('PARAMS','{}'))
C=load_cls(path); d=load_period(per); n=len(d['features']); ntr=n-min(800,int(.2*n))
F=d['features'].iloc[:ntr]; R=d['returns'].iloc[:ntr]; T=d['target'].iloc[:ntr]
def mk_target(Rv):
    cs=np.vstack([np.zeros((1,Rv.shape[1])),np.cumsum(Rv,0)]); m=len(Rv); i=np.arange(m)
    fw=cs[np.minimum(i+121,m)]-cs[np.minimum(i+1,m)]
    z=(fw-fw.mean(1,keepdims=True))/(fw.std(1,keepdims=True)+1e-12); return np.clip(z,-5,5)
def metrics(P,Rx,Tx,sl):
    P=P.iloc[sl]; Rx=Rx.iloc[sl]; Tx=Tx.iloc[sl]
    r=backtest(P.reset_index(drop=True),Rx.reset_index(drop=True))
    Pl=P.shift(1).fillna(0).values; g=(Pl*Rx[list(P.columns)].values).sum(1)
    a=P.values-P.values.mean(1,keepdims=True); b=Tx[list(P.columns)].values; den=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    ic=np.nanmean(np.where(den>0,(a*b).sum(1)/np.where(den>0,den,1),np.nan))
    return [r.mean()/r.std(), g.mean()/g.std(), ic]
def run(Fx,Rx,Tx):
    m=C()
    for k,v in PARAMS.items(): setattr(m,k,v)
    m.train(Fx,Tx); P=m.predict(Fx)
    return metrics(P,Rx,Tx,slice(None))+metrics(P,Rx,Tx,slice(-2000,None))
real=np.array(run(F,R,T))
rng=np.random.default_rng(7); nulls=[]
for k in range(N):
    p=rng.permutation(len(F))
    if mode=='perm':
        Fp=F.iloc[p].reset_index(drop=True); Rp=R.iloc[p].reset_index(drop=True); Tp=pd.DataFrame(mk_target(Rp.values),columns=R.columns)
        nulls.append(run(Fp,Rp,Tp))
    else:
        Tp=pd.DataFrame(T.values[p],index=T.index,columns=T.columns); nulls.append(run(F,R,Tp))
nulls=np.array(nulls)
if os.environ.get('DUMP'): np.save(os.environ['DUMP'], np.vstack([real[None], nulls]))
names=['net','gross','ic','net_tail','gross_tail','ic_tail']
out={nm:(round(real[i],4), round(nulls[:,i].mean(),4), round(nulls[:,i].std(),4), round(((nulls[:,i]>=real[i]).sum()+1)/(N+1),3)) for i,nm in enumerate(names)}
print(os.path.basename(path), mode, PARAMS, json.dumps(out))
