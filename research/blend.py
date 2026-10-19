"""Shared definition of the full-history blend so research and the submission agree."""
import sys; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
from lib2 import eigbasis, hedge, rank
def make(Z, F, wh=1.0, wr=0.75, span=336, k=4, scale_span=720, scaled=True):
    g=lambda key: Z[key].astype(float)
    f1=np.nan_to_num(F[0])
    V,ok=eigbasis(f1)
    base=-g('F6e')+.5*g('vol720')+.5*g('beta')
    hb=rank(hedge(base,V,ok,k))
    rev=(g('h6_m2')+g('h6_m1v'))/2
    S=ewm_np(base+wh*hb+wr*rev,span); S=S-S.mean(1,keepdims=True)
    if scaled:
        d1=np.diff(f1,axis=0,prepend=f1[:1]); d1=d1-d1.mean(1,keepdims=True)
        disp=np.sqrt(ewm_np((d1*d1).mean(1,keepdims=True),scale_span))[:,0]; sc=1/np.maximum(disp,1e-9)
        S=S*(sc/np.median(sc))[:,None]
    return S
