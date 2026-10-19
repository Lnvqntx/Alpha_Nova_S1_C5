import sys, json; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
from harness import pnl
cand=['F3m4n','F3m4','F2m4','F1m3','f5','f5e','F6','F6e','F6z','beta','r_m1v','r_m1','r_m2','absf5','volr','mkt_corr','vol720','vol','dF6','r_m30','skew']
TRAIN=(16,20,24,31); HOLD=(8,); CORRF=(31,16,24)
SPAN=336; CAP=0.38
S={};X={};ST={};DEMO={};PLAIN={}
def dm(a): return a-a.mean(1,keepdims=True)
for p in TRAIN+HOLD:
    Z=np.load(f'cache/fb_{p:03d}.npz'); X[p]=Z['X']; n=len(X[p]); ST[p]=max(6000,n-34000)
    S[p]={k:ewm_np(Z[k].astype(float),SPAN) for k in cand}
    if p in CORRF:
        DEMO[p]=dm(np.load(f'cache/demo_pred_{p:03d}.npy'))
        PLAIN[p]=[dm(ewm_np(Z[k].astype(float),sp)) for k in ('r_m1','r_m1v','r_m2') for sp in (72,168)]
    print('loaded',p,flush=True)
def xc(a,b):
    num=(a*b).sum(1); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return (num[ok]/den[ok]).mean()
def sig(w,p): return dm(sum(c*S[p][k] for k,c in w.items() if c))
def sh(w,p):
    P=sig(w,p); r,g,c=pnl(P[ST[p]:],X[p][ST[p]:]); return r.mean()/r.std()
def corrs(w):
    cd=[];cp=[]
    for p in CORRF:
        P=sig(w,p)[ST[p]:]; cd.append(xc(P,DEMO[p][ST[p]:])); cp.append(max(abs(xc(P,q[ST[p]:])) for q in PLAIN[p]))
    return max(cd), max(cp)
def obj(w):
    m=np.mean([sh(w,p) for p in TRAIN]); cd,cp=corrs(w)
    return m-0.05*max(0,cd-CAP)-0.05*max(0,cp-CAP), m, cd, cp
w=json.load(open('runs/exp56_w.json'))
best=obj(w); print('start', [round(x,4) for x in best], flush=True)
for it in range(20):
    trial=[]
    for k in cand:
        for d in [-0.5,-0.25,0.25,0.5]:
            w2=dict(w); w2[k]=w2.get(k,0)+d; o=obj(w2); trial.append((o[0],k,d,o))
    trial.sort(key=lambda t:-t[0]); sc,k,d,o=trial[0]
    if sc<=best[0]+0.0002: break
    w[k]=w.get(k,0)+d; best=o
    print(it, {a:b for a,b in w.items() if b}, 'mean',round(o[1],4),'demo',round(o[2],3),'plain',round(o[3],3),'| files',[round(sh(w,p),4) for p in TRAIN],'HOLD008',round(sh(w,8),4), flush=True)
json.dump(w,open('runs/exp59_w.json','w'))
