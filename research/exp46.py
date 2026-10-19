import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import ewm_np, START
from harness import pnl, load
import numpy as np
Z=ff.Z; X=Z['X']
F,_,_,_=load(31); f1=np.nan_to_num(F[0]); d1=np.diff(f1,axis=0,prepend=f1[:1]); d1=d1-d1.mean(1,keepdims=True)
disp={sp: np.sqrt(ewm_np((d1*d1).mean(1,keepdims=True),sp))[:,0] for sp in [168,720,2160]}
f1d=np.std(f1-f1.mean(1,keepdims=True),axis=1); disp36={sp: ewm_np(f1d[:,None],sp)[:,0] for sp in [168,720]}
w={'F6e':-1.0,'vol720':0.5,'beta':0.5}
S=sum(c*Z[k].astype(np.float64) for k,c in w.items()); S=ewm_np(S,336); S=S-S.mean(1,keepdims=True)
def sh(S):
    r,g,c=pnl(S[START:],X[START:]); th=[x.mean()/x.std() for x in np.array_split(r,3)]; return round(r.mean()/r.std(),4),[round(x,4) for x in th]
print('base', sh(S))
for nm,dd in list(disp.items())+[('f1_'+str(k),v) for k,v in disp36.items()]:
    sc=1/np.maximum(dd,1e-6); sc=sc/np.median(sc[START:])
    print('scale by 1/disp',nm, sh(S*sc[:,None]), ' sqrt', sh(S*np.sqrt(sc)[:,None]), flush=True)
