import sys; sys.path.insert(0,'research')
import numpy as np, json
from fastfull import ewm_np
from harness import pnl
cand=['F3m4n','F3m4','F2m4','F1m3','f5','f5e','F6','F6e','F6z','beta','r_m1v','r_m1','r_m2','absf5','volr','mkt_corr','vol720','dF6']
TRAIN=(16,20,24,31); HOLD=(8,)
SPAN=336
S={}; X={}; ST={}
for p in TRAIN+HOLD:
    Z=np.load(f'cache/fb_{p:03d}.npz'); X[p]=Z['X']; n=len(X[p]); ST[p]=max(6000,n-34000)
    S[p]={k:ewm_np(Z[k].astype(float),SPAN) for k in cand}
    print('loaded',p,flush=True)
def ev(w, files):
    out=[]
    for p in files:
        P=sum(c*S[p][k] for k,c in w.items() if c); P=P-P.mean(1,keepdims=True)
        r,g,c=pnl(P[ST[p]:],X[p][ST[p]:]); out.append(r.mean()/r.std())
    return np.array(out)
obj=lambda w: ev(w,TRAIN).mean()
w={'F3m4n':1,'F2m4':.5,'F1m3':-.5,'f5':.5,'F6':-.5,'beta':.5,'r_m1v':-.5}
best=obj(w); print('start', np.round(ev(w,TRAIN),4), round(best,4), 'holdout', np.round(ev(w,HOLD),4), flush=True)
for it in range(12):
    trial=[]
    for k in cand:
        for d in [-0.5,-0.25,0.25,0.5]:
            w2=dict(w); w2[k]=w2.get(k,0)+d; trial.append((obj(w2),k,d))
    trial.sort(reverse=True); sc,k,d=trial[0]
    if sc<=best+0.0002: break
    w[k]=w.get(k,0)+d; best=sc
    print(it, {a:b for a,b in w.items() if b}, 'train', np.round(ev(w,TRAIN),4), round(sc,4), 'HOLDOUT', np.round(ev(w,HOLD),4), flush=True)
json.dump(w,open('runs/exp56_w.json','w'))
