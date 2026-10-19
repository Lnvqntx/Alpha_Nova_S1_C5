import sys; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
from harness import pnl, load
B={p:np.load(f'cache/fb_{p:03d}.npz') for p in (16,24,31)}
SC={}
for p in B:
    F,_,_,_=load(p); f1=np.nan_to_num(F[0]); d1=np.diff(f1,axis=0,prepend=f1[:1]); d1=d1-d1.mean(1,keepdims=True)
    disp=np.sqrt(ewm_np((d1*d1).mean(1,keepdims=True),720))[:,0]; sc=1/np.maximum(disp,1e-9); SC[p]=sc/np.median(sc)
def ev(w, span=336, scaled=False):
    out=[]
    for p,Z in B.items():
        X=Z['X']; n=len(X); st=max(6000,n-34000)
        S=sum(c*Z[k].astype(float) for k,c in w.items()); S=ewm_np(S,span); S=S-S.mean(1,keepdims=True)
        if scaled: S=S*SC[p][:,None]
        r,g,c=pnl(S[st:],X[st:]); out.append(r.mean()/r.std())
    return np.round(out,4), round(min(out),4), round(np.mean(out),4)
tests={
 'range':{'F3m4n':1},'range+F2m4':{'F3m4n':1,'F2m4':1},
 'range-F1m3':{'F3m4n':1,'F1m3':-1},
 'range set':{'F3m4n':1,'F2m4':.5,'F1m3':-.5},
 'range set+f5':{'F3m4n':1,'F2m4':.5,'F1m3':-.5,'f5':.5},
 'range set+f5-F6':{'F3m4n':1,'F2m4':.5,'F1m3':-.5,'f5':.5,'F6':-.5},
 'range set+f5-F6+beta':{'F3m4n':1,'F2m4':.5,'F1m3':-.5,'f5':.5,'F6':-.5,'beta':.5},
 'all robust+mom':{'F3m4n':1,'F2m4':.5,'F1m3':-.5,'f5':.5,'F6':-.5,'beta':.5,'r_m1v':-.5},
}
for span in [336,720]:
    for nm,w in tests.items():
        a=ev(w,span); b=ev(w,span,True)
        print(f'span{span} {nm:22s} files {a[0]} min {a[1]} mean {a[2]} | scaled {b[0]} mean {b[2]}', flush=True)
