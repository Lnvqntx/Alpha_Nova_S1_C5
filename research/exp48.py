import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import ewm_np, START, stats
from harness import load
import numpy as np
Z=ff.Z
F,_,_,_=load(31); f1=np.nan_to_num(F[0]); fwd36=np.zeros_like(f1); 
# realized raw 36h return AFTER a position taken at t-36 is f1(t); position-proxy pnl at t: <S(t-36), f1(t)>
def lagk(a,l): o=np.zeros_like(a); o[l:]=a[:-l]; return o
facs={'carry':-Z['F6e'].astype(float),'vol':Z['vol720'].astype(float),'beta':Z['beta'].astype(float),'hrev':Z['h6_m1v'].astype(float),'hrev2':Z['h6_m2'].astype(float),'rev':Z['r_m2'].astype(float),'mom':-Z['r_m30'].astype(float)}
sm={k:ewm_np(v,336) for k,v in facs.items()}
f1d=f1-f1.mean(1,keepdims=True)
def realized(S, W):
    p=(lagk(S,36)*f1d).sum(1)/ (np.abs(S).sum(1)+1e-9)   # raw-return proxy pnl per row (overlapping 36h)
    m=ewm_np(p[:,None],W)[:,0]; v=np.sqrt(ewm_np((p**2)[:,None],W)[:,0])+1e-12
    return m/v
for W in [720,2160,4320]:
    for keys in [['carry','vol','beta','hrev'],['carry','vol','beta','hrev','hrev2','rev','mom']]:
        tot=0
        for k in keys:
            q=realized(sm[k],W); wt=np.maximum(q,0)
            tot=tot+wt[:,None]*sm[k]
        tot=tot-tot.mean(1,keepdims=True)
        print('W',W,keys, *stats(tot), flush=True)
base=sm['carry']+0.5*sm['vol']+0.5*sm['beta']; print('static base', *stats(base-base.mean(1,keepdims=True)))
