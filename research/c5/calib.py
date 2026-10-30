"""Calibrate local test proxy vs site: long-history monthly walk-forward on one file, store gross pnl and turnover
so Sharpe can be recomputed at any cost level. python calib.py tag path [per] [params-json]"""
import sys, json, numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,'research')
import warnings; warnings.filterwarnings('ignore')
from classeval import load_cls
from data_loader import load_period
tag,path=sys.argv[1],sys.argv[2]; per=sys.argv[3] if len(sys.argv)>3 else '031'; params=json.loads(sys.argv[4]) if len(sys.argv)>4 else {}
C=load_cls(path); d=load_period(per); F,R,T=d['features'],d['returns'],d['target']; n=len(F); start=max(4000,n-33332)
Ps=[]
for s in range(start,n,744):
    e=min(n,s+744); m=C()
    for k,v in params.items(): setattr(m,k,v)
    if hasattr(m,'generate_features'): m.generate_features(F)
    m.train(F.iloc[:s],T.iloc[:s]); P=m.predict(F.iloc[s:e]); Ps.append(P[list(R.columns)].values)
P=np.vstack(Ps); X=R.iloc[start:n].values
Pl=np.vstack([np.zeros((1,P.shape[1])),P[:-1]]); Pl2=np.vstack([np.zeros((1,P.shape[1])),Pl[:-1]])
g=np.nansum(Pl*X,1); to=np.abs(Pl-Pl2).sum(1)
np.savez(f'cache/calib_{tag}_{per}.npz',g=g,to=to,P=P.astype(np.float32))
for c in [0,5e-4,1e-3,2e-3]:
    r=g-c*to; print(tag,per,'cost %.4f sharpe %.4f'%(c,r.mean()/r.std()),flush=True)
