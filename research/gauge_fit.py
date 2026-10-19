"""Test: g_t = H(O t_t) O with fixed O (19x20) and Householder H mapping a->e0."""
import numpy as np, sys; sys.path.insert(0,'research')
from scipy.optimize import minimize
from harness import load
p=int(sys.argv[1]) if len(sys.argv)>1 else 31
g=np.load(f'data/train/gauge/{p:03d}.small.gauge.npy'); F,X,T,D=load(p); n=T.shape[0]
tt=g[:,0,:]                      # unit demeaned target per row
e0=np.zeros(19); e0[0]=1
def H(a):
    u=a-e0; nu=np.linalg.norm(u)
    if nu<1e-12: return np.eye(19)
    u/=nu; return np.eye(19)-2*np.outer(u,u)
s=0; idx=np.arange(0,800,7)
def O_of(a): a=a/np.linalg.norm(a); return H(a)@g[s]
def loss(a):
    O=O_of(a); L=0
    for t in idx: L+=np.sum((g[t]-H(O@tt[t])@O)**2)
    return L/len(idx)
best=None
rng=np.random.default_rng(0)
for k in range(int(sys.argv[2]) if len(sys.argv)>2 else 8):
    a0=rng.normal(size=19)
    r=minimize(loss,a0,method='L-BFGS-B',options={'maxiter':400})
    if best is None or r.fun<best.fun: best=r
    print(k, r.fun, flush=True)
O=O_of(best.x)
errs=[np.abs(g[t]-H(O@tt[t])@O).max() for t in range(800)]
print('max abs err over all 800 rows', np.max(errs), 'median', np.median(errs))
np.save(f'cache/O_{p:03d}.npy',O)
