import sys; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return float(((a*b).sum(1)[ok]/den[ok]).mean())
for p in (31,16,8):
    Z=np.load(f'cache/fb_{p:03d}.npz'); n=len(Z['X']); st=max(6000,n-34000)
    g=lambda k: ewm_np(Z[k].astype(float),336)[st:]
    rng=g('F3m4n')+.5*g('F2m4')-.5*g('F1m3')+.5*g('f5')-.5*g('skew')
    carry=-.5*g('F6')-.75*g('F6z')+.25*g('beta')+.5*g('vol')
    mom=-.5*g('r_m1v')-.5*g('r_m2')+.5*g('r_m30')
    v7=rng+carry+mom
    demo=dm(np.load(f'cache/demo_pred_{p:03d}.npy')[st:]) if p in (31,16) else None
    print(p,'corr(v7,rng)',round(xc(v7,rng),3),'(v7,carry)',round(xc(v7,carry),3),'(v7,mom)',round(xc(v7,mom),3),'(rng,carry)',round(xc(rng,carry),3),'(rng,mom)',round(xc(rng,mom),3),'(carry,mom)',round(xc(carry,mom),3),
          '| demo vs rng/carry/mom', None if demo is None else (round(xc(demo,rng),3),round(xc(demo,carry),3),round(xc(demo,mom),3)), flush=True)
