import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np, os
from fullwf import run
def st_of(p): return max(6000,len(np.load(f'cache/{p}.npz')['X'])-34000)
items=[('v7','submissions/steady_multi_v7.py'),('v9','submissions/range_flow_v9.py'),('v3','submissions/hedged_reversal_v3_orth.py'),('v2','submissions/hedged_reversal_v2_ens.py')]
for p in sys.argv[1:]:
    for name,path in items:
        fn=f'cache/ref_{name}_{p}.npy'
        if os.path.exists(fn): continue
        sv=[]; r=run(path,{},per=p,start=st_of(p),retrain_every=3,save=sv); np.save(fn,np.concatenate(sv)); print(name,p,r['sharpe'],flush=True)
