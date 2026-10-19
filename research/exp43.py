import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import stats, wf_ridge, fixed
import numpy as np
allk=[k for k in ff.Z.files if k not in ('X','T')]
core=['F6','F6e','vol','vol720','beta','F3m4','F1m3','F2m4','r_m1','r_m2','r_m7','r_m30','h6_m2','h6_m7','absf5','f5e']
for hl in [1500,3000,6000,12000]:
    for nm,names in [('core',core),('all',allk)]:
        S,W=wf_ridge(names, span=336, lam=1.0, halflife=hl)
        print(f'hl{hl} {nm:5s}', *stats(S), flush=True)
