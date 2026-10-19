"""Run a submission's long-history walk-forward on a file, save predictions aligned to rows -> cache/lhP_{name}_{per}.npy"""
import sys, numpy as np, time; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import warnings; warnings.filterwarnings('ignore')
import fullwf
name, path = sys.argv[1], sys.argv[2]; per=sys.argv[3] if len(sys.argv)>3 else '031'
start=int(sys.argv[4]) if len(sys.argv)>4 else None
d=fullwf.data(per); n=len(d['features'])
st=start if start else max(2000, n-33332)
save=[]; t=time.time()
res=fullwf.run(path, per=per, start=st, save=save)
P=np.full((n,20),np.nan); P[st:]=np.concatenate(save)
np.save(f'cache/lhP_{name}_{per}.npy',P)
print(name, per, 'start',st, res, f'{time.time()-t:.0f}s', flush=True)
