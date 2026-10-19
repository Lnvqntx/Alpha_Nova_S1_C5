import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import ewm_np, START, stats
from harness import load
from lib2 import eigbasis, hedge, rank
import numpy as np
Z=ff.Z
F,_,_,_=load(31); f1=np.nan_to_num(F[0])
d1=np.diff(f1,axis=0,prepend=f1[:1]); d1d=d1-d1.mean(1,keepdims=True)
disp=np.sqrt(ewm_np((d1d*d1d).mean(1,keepdims=True),720))[:,0]; sc=1/np.maximum(disp,1e-9); sc=sc/np.median(sc[START:])
V,ok=eigbasis(f1)
g=lambda k: Z[k].astype(float)
base=-g('F6e')+.5*g('vol720')+.5*g('beta')
hb4=rank(hedge(base,V,ok,4))
rev=(g('h6_m2')+g('h6_m1v'))/2
def show(name,S,span=336):
    S=ewm_np(S,span); S=S-S.mean(1,keepdims=True); a=stats(S); b=stats(S*sc[:,None])
    print(f'{name:34s}', a[0], a[2], '| scaled', b[0], b[2], flush=True)
show('base',base)
show('hb4',hb4)
for a in [0.5,1.0]:
    show(f'base+{a}*hb4', base+a*hb4)
for a in [0.25,0.5,0.75]:
    show(f'base+{a}*rev', base+a*rev)
    show(f'base+hb4+{a}*rev', base+hb4+a*rev)
