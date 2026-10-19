"""Correlation of the robust blend with demo_engineered, plain reversal family and v5 over the full history (file 031 and 016)."""
import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np, pandas as pd
from fastfull import ewm_np
from classeval import load_cls
from data_loader import load_period
w=json.load(open('runs/exp56_w.json'))
def xc(a,b):
    a=a-a.mean(1,keepdims=True); b=b-b.mean(1,keepdims=True); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0
    return float(((a*b).sum(1)[ok]/den[ok]).mean())
for per in ['031','016']:
    Z=np.load(f'cache/fb_{per}.npz'); n=len(Z['X']); st=max(6000,n-34000)
    S=sum(c*ewm_np(Z[k].astype(float),336) for k,c in w.items() if c)
    d=load_period(per); F=d['features']; T=d['target']
    cols=sorted(d['returns'].columns,key=lambda c:int(c.split('.')[-1]))
    res={}
    for nm,path in [('demo','demo_engineered.py'),('v5','submissions/idio_reversal_v5.py')]:
        C=load_cls(path); m=C()
        if hasattr(m,'generate_features'): m.generate_features(F)
        mid=st+(n-st)//2
        m.train(F.iloc[:st],T.iloc[:st]); P=m.predict(F.iloc[st:])[cols].values
        res[nm]=round(xc(S[st:],P),3)
    for k in ['r_m1','r_m2','r_m1v']:
        for sp in [72,168]:
            res[f'plain {k} ewm{sp}']=round(xc(S[st:],ewm_np(Z[k].astype(float),sp)[st:]),3)
    print(per, res, flush=True)
