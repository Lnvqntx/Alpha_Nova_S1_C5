import sys, pickle; sys.path.insert(0,'research')
from fast import ewm_np, BURN
from harness import pnl
from util import xsc_series
import numpy as np
C,XX=pickle.load(open('cache/comps.pkl','rb'))
keys=list(C[0])
S={k:[ewm_np(C[i][k].astype(float),96)[BURN:] for i in range(31)] for k in keys}
for k in keys:
    r=np.concatenate([pnl(S[k][i],XX[i])[0] for i in range(31)]); print(k, round(r.mean()/r.std(),4))
print('corr matrix'); print('      '+' '.join(f'{k:>7s}' for k in keys))
for a in keys:
    print(f'{a:6s}',' '.join(f'{np.mean([np.nanmean(xsc_series(S[a][i],S[b][i])) for i in range(31)]):7.2f}' for b in keys))
