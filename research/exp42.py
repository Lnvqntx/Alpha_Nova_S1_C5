import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import stats, wf_ridge, ewm_np
import numpy as np
sets={
 'carry/vol/beta':['F6','F6e','vol','vol720','beta'],
 '+range':['F6','F6e','vol','vol720','beta','F3m4','F1m3','F2m4'],
 '+rev':['F6','F6e','vol','vol720','beta','F3m4','F1m3','F2m4','r_m1','r_m2','r_m7','r_m30','h6_m2','h6_m7'],
 'all':[k for k in ff.Z.files if k not in ('X','T')],
}
for nm,names in sets.items():
    for sp in [168,336]:
        S,W=wf_ridge(names, span=sp, lam=1.0)
        print(f'{nm:15s} span{sp}', *stats(S), flush=True)
