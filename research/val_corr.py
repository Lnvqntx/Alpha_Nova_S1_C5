"""Validation-window correlation of a submission vs cached val-window predictions of v5,v7,v9,v3,v2,demo (+plain feats)."""
import sys, json, pickle; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np
from classeval import load_cls
from data_loader import load_period
from lib2 import ewm
V=pickle.load(open('cache/valwin.pkl','rb'))
path=sys.argv[1]; params=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return float(((a*b).sum(1)[ok]/den[ok]).mean())
C=load_cls(path); acc={}
for p,rec in V.items():
    d=load_period(f'{p:03d}'); F=d['features']; n=len(F); v=min(800,int(.2*n)); ntr=n-v
    cols=sorted(d['returns'].columns,key=lambda c:int(c.split('.')[-1]))
    m=C()
    for k,val in params.items(): setattr(m,k,val)
    if hasattr(m,'generate_features'): m.generate_features(F)
    m.train(F.iloc[:ntr],d['target'].iloc[:ntr]); P=m.predict(F.iloc[ntr:])[cols].values
    for name in ('v5','v7','v9','v3','v2','demo'): acc.setdefault(name,[]).append(xc(P,rec[name]))
    for k in ('r_m1','r_m2','r_m1v'):
        for sp in (72,168):
            acc.setdefault('plain_'+k+str(sp),[]).append(xc(P,ewm(rec['feat'][k],sp)[1500:]))
res={k:round(float(np.mean(v)),3) for k,v in acc.items()}
pl=max(abs(v) for k,v in res.items() if k.startswith('plain'))
print('VALWIN', path, params, {k:v for k,v in res.items() if not k.startswith('plain')}, 'plain_max', pl, flush=True)
