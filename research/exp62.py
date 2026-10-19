"""Range-family search: maximize mean full-history Sharpe over train files, with |corr| caps vs v5, demo, plain reversal, carry sleeve."""
import sys, json; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
from harness import pnl
cand=['F3m4n','F3m4','F2m4','F1m3','f5','f5e','absf5','beta','volr','vol720','mkt_corr','skew','r_m30','r_m1v','F1m2']
TRAIN=('016','020','024','031'); HOLD=('008',); CORRF=('031','016','008','024','020')
SPAN=int(sys.argv[1]) if len(sys.argv)>1 else 336; CAP=0.30
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    num=(a*b).sum(1); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return (num[ok]/den[ok]).mean()
S={};X={};ST={};BL={}
for p in TRAIN+HOLD:
    Z=np.load(f'cache/fb_{p}.npz'); X[p]=Z['X']; n=len(X[p]); st=max(6000,n-34000); ST[p]=st
    S[p]={k:ewm_np(Z[k].astype(float),SPAN)[st:] for k in cand}
    g=lambda k,sp: ewm_np(Z[k].astype(float),sp)[st:]
    bl={'v5':dm(np.load(f'cache/ref_v5_{p}.npy')),'demo':dm(np.load(f'cache/ref_demo_{p}.npy'))}
    for k in ('r_m1','r_m1v','r_m2'):
        for sp in (72,168): bl[f'plain_{k}_{sp}']=dm(g(k,sp))
    bl['carry']=dm(-.5*g('F6',336)-.75*g('F6z',336)+.25*g('beta',336)+.5*g('vol',336))
    BL[p]=bl; print('loaded',p,flush=True)
def sig(w,p): return dm(sum(c*S[p][k] for k,c in w.items() if c))
def sh(w,p):
    P=sig(w,p); r,g,c=pnl(P,X[p][ST[p]:]); return r.mean()/r.std()
def corrs(w):
    worst={}
    for p in CORRF:
        P=sig(w,p)
        for nm,B in BL[p].items():
            key='plain' if nm.startswith('plain') else nm
            worst[key]=max(worst.get(key,0),abs(xc(P,B)))
    return worst
def obj(w):
    m=np.mean([sh(w,p) for p in TRAIN]); c=corrs(w); pen=sum(max(0,v-CAP) for v in c.values())
    return m-0.1*pen, m, c
w={'F3m4n':1,'F2m4':.5,'F1m3':-.5,'f5':.5,'skew':-.5}
best=obj(w); print('start mean',round(best[1],4),{k:round(v,3) for k,v in best[2].items()},'HOLD',round(sh(w,'008'),4),flush=True)
for it in range(16):
    trial=[]
    for k in cand:
        for d in [-0.5,-0.25,0.25,0.5]:
            w2=dict(w); w2[k]=round(w2.get(k,0)+d,2); o=obj(w2); trial.append((o[0],k,d,o))
    trial.sort(key=lambda t:-t[0]); sc,k,d,o=trial[0]
    if sc<=best[0]+0.0002: break
    w[k]=round(w.get(k,0)+d,2); best=o
    print(it,{a:b for a,b in w.items() if b},'mean',round(o[1],4),'files',[round(sh(w,p),4) for p in TRAIN],'HOLD008',round(sh(w,'008'),4),'corr',{k:round(v,3) for k,v in o[2].items()},flush=True)
json.dump(w,open(f'runs/exp62_w_{SPAN}.json','w'))
