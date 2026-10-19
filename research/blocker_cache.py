"""Cache full-history walk-forward predictions of reference models (v5, demo) per file, aligned to rows [st, n)."""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np, os
from fullwf import run
def st_of(p): return max(6000,len(np.load(f'cache/{p}.npz')['X'])-34000)
for p in sys.argv[1:]:
    for name,path in [('v5','submissions/idio_reversal_v5.py'),('demo','demo_engineered.py')]:
        fn=f'cache/ref_{name}_{p}.npy'
        if os.path.exists(fn): continue
        sv=[]; r=run(path,{},per=p,start=st_of(p),retrain_every=3,save=sv); np.save(fn,np.concatenate(sv)); print(name,p,r['sharpe'],flush=True)
