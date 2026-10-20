"""Gate hypothesis C: retrain on label-shuffled training data, score OUT-OF-SAMPLE on the validation rows
(net Sharpe and IC), compare real vs null. Also 'D': label shuffle by circular shift (keeps autocorrelation)."""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
from evaluation import backtest
path, mode, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); per=sys.argv[4] if len(sys.argv)>4 else '031'
PARAMS=json.loads(os.environ.get('PARAMS','{}'))
C=load_cls(path); d=load_period(per); F,R,T=d['features'],d['returns'],d['target']; n=len(F); nv=min(800,int(.2*n)); ntr=n-nv
def run(Ttr):
    m=C()
    for k,v in PARAMS.items(): setattr(m,k,v)
    if hasattr(m,'generate_features'): m.generate_features(F)
    m.train(F.iloc[:ntr],Ttr); P=m.predict(F.iloc[ntr:])
    r=backtest(P.reset_index(drop=True),R.iloc[ntr:].reset_index(drop=True))
    a=P.values-P.values.mean(1,keepdims=True); b=T.iloc[ntr:][list(P.columns)].values; den=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    ic=np.nanmean(np.where(den>0,(a*b).sum(1)/np.where(den>0,den,1),np.nan))
    return [r.mean()/r.std(), ic]
real=np.array(run(T.iloc[:ntr])); rng=np.random.default_rng(3); nulls=[]
for k in range(N):
    if mode=='shuffle': p=rng.permutation(ntr); Tp=pd.DataFrame(T.iloc[:ntr].values[p],index=T.index[:ntr],columns=T.columns)
    else: s=rng.integers(2000,ntr-2000); Tp=pd.DataFrame(np.roll(T.iloc[:ntr].values,s,axis=0),index=T.index[:ntr],columns=T.columns)
    nulls.append(run(Tp))
nulls=np.array(nulls)
print(os.path.basename(path), mode, PARAMS, {nm:(round(real[i],4),round(nulls[:,i].mean(),4),round(nulls[:,i].std(),4),round((real[i]-nulls[:,i].mean())/max(nulls[:,i].std(),1e-9),1),round(float((nulls[:,i]>=real[i]).mean()),2)) for i,nm in enumerate(['val_net','val_ic'])})
