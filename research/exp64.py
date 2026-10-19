import sys; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
C={
 'beta':{'beta':1,'vol':-0.5,'vol720':-0.5,'f5e':0.5,'F6e':-0.5,'F6z':-0.5,'F3m4n':0.25},
 'vol720':{'vol720':1,'F6e':0.5,'vol':-0.5,'F6':0.5,'f5e':0.75,'r_m30':0.5,'F6z':-0.75,'f5':1.0,'h6_m14':-0.5,'F1m3':-0.5},
 'r_m30':{'r_m30':1.25,'absf5':-0.5,'f5e':-0.5,'F6e':-1.0,'beta':0.5,'r_m14':-0.75,'f5':0.5,'h6_m14':-0.5,'F3m4n':0.5,'F3m4':0.5,'F1m3':-0.5},
 'absf5':{'absf5':0.5,'volr':-0.5,'F3m4n':1.5,'h6_m14':-0.5,'f5e':0.5,'f5':1.0,'F6z':-0.5},
 'volr':{'volr':1,'f5':0.5,'h6_m14':-0.5,'f5e':0.5,'dF6':-0.5,'F3m4n':1.0,'F3m4':0.25},
}
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return float(((a*b).sum(1)[ok]/den[ok]).mean())
for p in ('031','016','024'):
    Z=np.load(f'cache/fb_{p}.npz'); n=len(Z['X']); st=max(6000,n-34000)
    g=lambda k,sp=600: ewm_np(Z[k].astype(float),sp)[st:]
    fam={'range+flow':g('F3m4n')+.5*g('F2m4')-.5*g('F1m3')+.5*g('f5')+g('f5e')-.5*g('skew'),
         'range only':g('F3m4n')+.5*g('F2m4')-.5*g('F1m3')-.5*g('skew'),
         'flow only':g('f5')+g('f5e'),
         'carry':-.5*g('F6',336)-.75*g('F6z',336)+.25*g('beta',336)+.5*g('vol',336)}
    for nm,w in C.items():
        S=sum(c*g(k) for k,c in w.items())
        print(p, f'{nm:7s}', {f:round(xc(S,v),3) for f,v in fam.items()}, flush=True)
