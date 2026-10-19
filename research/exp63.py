"""Search: max mean full-history Sharpe with |corr| <= CAP vs v5, v7, v9, v2, v3, demo, plain, carry (refs on 031/016)."""
import sys, json; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
from harness import pnl
SPAN=int(sys.argv[1]) if len(sys.argv)>1 else 600; CAP=float(sys.argv[2]) if len(sys.argv)>2 else 0.30
cand=['F3m4n','F2m4','F1m3','f5','f5e','absf5','beta','volr','vol720','vol','mkt_corr','skew','r_m30','r_m14','h6_m30','h6_m14','h6_m7','r_m7','F6','F6e','F6z','dF6','F1m2','F3m4','h6_m1v','h6_m2']
TRAIN=('016','020','024','031'); HOLD=('008',); CORRF=('031','016')
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    num=(a*b).sum(1); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return (num[ok]/den[ok]).mean()
S={};X={};BL={}
for p in TRAIN+HOLD:
    Z=np.load(f'cache/fb_{p}.npz'); X0=Z['X']; n=len(X0); st=max(6000,n-34000); X[p]=X0[st:]
    S[p]={k:ewm_np(Z[k].astype(float),SPAN)[st:] for k in cand}
    if p in CORRF:
        g=lambda k,sp: ewm_np(Z[k].astype(float),sp)[st:]
        bl={m:dm(np.load(f'cache/ref_{m}_{p}.npy')) for m in ('v5','v7','v9','v2','v3','demo')}
        for k in ('r_m1','r_m1v','r_m2'):
            for sp in (72,168): bl[f'plain_{k}{sp}']=dm(g(k,sp))
        bl['carry']=dm(-.5*g('F6',336)-.75*g('F6z',336)+.25*g('beta',336)+.5*g('vol',336))
        BL[p]=bl
    print('loaded',p,flush=True)
def sig(w,p): return dm(sum(c*S[p][k] for k,c in w.items() if c))
def sh(w,p):
    P=sig(w,p); r,g,c=pnl(P,X[p]); return r.mean()/r.std()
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
    return m-0.2*pen, m, c
starts=[{'beta':1},{'vol720':1},{'r_m30':1},{'absf5':1},{'volr':1},{'h6_m30':1}]
best_all=None
for w in starts:
    best=obj(w)
    for it in range(14):
        trial=[]
        for k in cand:
            for d in [-0.5,-0.25,0.25,0.5]:
                w2=dict(w); w2[k]=round(w2.get(k,0)+d,2); o=obj(w2); trial.append((o[0],k,d,o))
        trial.sort(key=lambda t:-t[0]); sc,k,d,o=trial[0]
        if sc<=best[0]+0.0002: break
        w[k]=round(w.get(k,0)+d,2); best=o
    print('start',list(starts[starts.index(w)] if w in starts else w)[:1],'->',{a:b for a,b in w.items() if b},'obj',round(best[0],4),'mean',round(best[1],4),'files',[round(sh(w,p),4) for p in TRAIN],'HOLD',round(sh(w,'008'),4),'corr',{k:round(v,3) for k,v in best[2].items()},flush=True)
    if best_all is None or best[0]>best_all[0]: best_all=(best[0],dict(w))
json.dump(best_all[1],open(f'runs/exp63_w_{SPAN}_{CAP}.json','w')); print('BEST',best_all)
