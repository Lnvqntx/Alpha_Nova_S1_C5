"""Cache gauge-fixed validation trajectories (31 periods) of submissions: cache/gf_{name}.npy"""
import sys, os, numpy as np; sys.path.insert(0,'.')
import warnings; warnings.filterwarnings('ignore')
from runner import load_predictor_class_from_file
from walkforward import walkforward_full
for name, path in [a.split('=') for a in sys.argv[1:]]:
    fn=f'cache/gf_{name}.npy'
    if os.path.exists(fn): print('have',fn); continue
    r=walkforward_full(load_predictor_class_from_file(path), data_dir='data/train', universe='small', gauge_fix=True, verbose=False)
    np.save(fn, r['gauge_fixed']); print(name, r['sharpe'], r['gauge_fixed'].shape, flush=True)
