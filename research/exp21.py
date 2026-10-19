import sys, pickle; sys.path.insert(0,'research')
from fast import ewm_np, BURN
from harness import pnl
from util import dm, xsc_series
import numpy as np
C,XX=pickle.load(open('cache/comps.pkl','rb'))
odd=range(0,31,2); even=range(1,31,2)
def sig(i,w,span=96):
    S=sum(a*C[i][k].astype(np.float64) for k,a in w.items()); return ewm_np(S,span)[BURN:]
def sc(w,span=96,per=range(31)):
    R=[pnl(sig(i,w,span),XX[i])[0] for i in per]; r=np.concatenate(R); return round(r.mean()/r.std(),4)
def corr(w1,w2,span=96):
    return round(np.mean([np.nanmean(xsc_series(sig(i,w1,span),sig(i,w2,span))) for i in range(31)]),3)
tests={
 'r72':{'r72':1},'h72':{'h72':1},'h108':{'h108':1},'h36':{'h36':1},'h36v':{'h36v':1},
 'h72+h108':{'h72':1,'h108':1},
 'h72+h108+h36v':{'h72':1,'h108':1,'h36v':.5},
 'h72+h108+F6e':{'h72':1,'h108':1,'F6e':.5},
 'h72+h108+h36v+F6e':{'h72':1,'h108':1,'h36v':.5,'F6e':.5},
 'h72+h108+h36v+F6e-mom':{'h72':1,'h108':1,'h36v':.5,'F6e':.5,'mom1080':-.25},
 'hall+nF5':{'h72':1,'h108':1,'h36v':.5,'F6e':.5,'nF5':.3},
}
for k,w in tests.items():
    print(f'{k:24s}', 'all',sc(w),'odd',sc(w,per=odd),'even',sc(w,per=even),'span72',sc(w,72),'span144',sc(w,144),'corr w r72',corr(w,{'r72':1}),flush=True)
