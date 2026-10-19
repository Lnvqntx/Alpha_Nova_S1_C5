import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import ewm_np, START, STEP
from harness import pnl
import numpy as np
Z=ff.Z; X=Z['X']; n=len(X)
cand=['F6e','F6','vol','vol720','beta','h6_m1v','h6_m2','f5','F3m4','volr','r_m30','absf5','h6_m7']
A={k:Z[k].astype(np.float64) for k in cand}
# month masks for odd/even split
mid=np.arange(n); mon=(mid-START)//STEP
def scale_series(F1disp_span=None):
    return None
def evalw(w, span=336, part=None, scale=None):
    S=sum(c*A[k] for k,c in w.items() if c!=0); S=ewm_np(S,span); S=S-S.mean(1,keepdims=True)
    if scale is not None: S=S*scale[:,None]
    r,g,c=pnl(S[START:],X[START:]); m=mon[START:]
    if part=='odd': r=r[m%2==1]
    elif part=='even': r=r[m%2==0]
    return r.mean()/r.std()
w={'F6e':-1.0,'vol720':0.5,'beta':0.5}
best=evalw(w,part='odd'); print('start odd',round(best,4),'even',round(evalw(w,part='even'),4),flush=True)
for it in range(8):
    trial=[]
    for k in cand:
        for d in [-0.5,-0.25,0.25,0.5]:
            w2=dict(w); w2[k]=w2.get(k,0)+d; trial.append((evalw(w2,part='odd'),k,d))
    trial.sort(reverse=True); sc,k,d=trial[0]
    if sc<=best+0.0003: break
    w[k]=w.get(k,0)+d; best=sc
    print(it, {a:round(b,2) for a,b in w.items() if b}, 'odd',round(sc,4),'even',round(evalw(w,part='even'),4),'all',round(evalw(w),4),flush=True)
import json; json.dump(w,open('runs/exp45_w.json','w'))
