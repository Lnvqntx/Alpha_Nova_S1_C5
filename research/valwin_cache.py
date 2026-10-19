"""Per-period validation-window predictions of submissions + light feature set (smoothed ranks), periods 1..31 step 3."""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np, pandas as pd, os, pickle
from classeval import load_cls
from data_loader import load_period
from lib2 import rank, ewm, lag, s36
PER=list(range(1,32,3))
models=[('v5','submissions/idio_reversal_v5.py'),('v7','submissions/steady_multi_v7.py'),('v9','submissions/range_flow_v9.py'),('v3','submissions/hedged_reversal_v3_orth.py'),('v2','submissions/hedged_reversal_v2_ens.py'),('demo','demo_engineered.py')]
def feats(F):
    f1,f2,f3,f4,f6=[np.nan_to_num(F[f'Feature.{i}'].values.astype(float)) for i in (1,2,3,4,6)]
    f5=np.sign(F['Feature.5'].values)*np.log1p(np.abs(np.nan_to_num(F['Feature.5'].values.astype(float))))
    d1=np.diff(f1,axis=0,prepend=f1[:1]); vol=np.sqrt(ewm(d1*d1,168)).clip(1e-8); v720=ewm(d1*d1,720)
    mkt=f1.mean(1,keepdims=True)
    base={'F3m4n':(f3-f4)/vol,'F3m4':f3-f4,'F2m4':f2-f4,'F1m3':f1-f3,'F1m2':f1-f2,'f5':f5,'f5e':ewm(f5,72),'absf5':ewm(np.abs(f5),72),
          'F6':f6,'F6e':ewm(f6,168),'vol':vol,'vol720':np.sqrt(v720),'beta':ewm((f1-mkt)*mkt,720),'skew':ewm(d1**3,720)/np.power(v720+1e-14,1.5),
          'r_m1':-f1,'r_m2':-s36(f1,2),'r_m7':-s36(f1,7),'r_m30':-s36(f1,30),'r_m1v':-f1/vol,'F1':f1,'F2':f2,'F3':f3,'F4':f4}
    return {k:rank(v) for k,v in base.items()}
out={}
for p in PER:
    d=load_period(f'{p:03d}'); F=d['features']; n=len(F); v=min(800,int(.2*n)); ntr=n-v
    cols=sorted(d['returns'].columns,key=lambda c:int(c.split('.')[-1]))
    Fs=F.reindex(columns=pd.MultiIndex.from_product([[f'Feature.{i}' for i in range(1,7)],cols]))
    rec={'feat':{k:a[ntr-1500:] for k,a in feats(Fs).items()}}
    for name,path in models:
        C=load_cls(path); m=C()
        if hasattr(m,'generate_features'): m.generate_features(F)
        m.train(F.iloc[:ntr],d['target'].iloc[:ntr]); rec[name]=m.predict(F.iloc[ntr:])[cols].values
    out[p]=rec; print(p,flush=True)
pickle.dump(out,open('cache/valwin.pkl','wb'))
