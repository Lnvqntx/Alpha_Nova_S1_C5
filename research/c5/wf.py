"""Walk-forward learned model on ranked library features. Long-history IC + net Sharpe after smoothing."""
import sys, numpy as np, pandas as pd, time; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
from lib import library, rk, dm, ewm
from harness import pnl
def csc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>1e-12
    return np.where(ok,(a*b).sum(1)/np.where(ok,den,1),np.nan)
_C={}
def design(p, keys=None):
    if p not in _C:
        z=np.load(f'cache/{p:03d}.npz'); F,X,T=z['F'],np.nan_to_num(z['X']),z['T']
        L=library(F); names=sorted(L)
        A=np.stack([rk(L[k]).astype(np.float32) for k in names],-1)
        _C[p]=(A,X,T,names)
    A,X,T,names=_C[p]
    if keys is not None: idx=[names.index(k) for k in keys]; return A[...,idx],X,T,keys
    return A,X,T,names
def fit(A,y,model,seed=0):
    ok=np.isfinite(y)
    A=A[ok]; y=y[ok]
    if model=='ridge':
        K=A.shape[1]; w=np.linalg.solve(A.T@A+1e-1*len(y)*np.eye(K)/K, A.T@y); return lambda Z: Z@w
    import lightgbm as lgb
    prm=dict(objective='regression',learning_rate=0.03,num_leaves=15,min_data_in_leaf=2000,feature_fraction=0.7,
             bagging_fraction=0.7,bagging_freq=1,lambda_l2=10,verbose=-1,seed=seed,num_threads=2)
    b=lgb.train(prm,lgb.Dataset(A,y),num_boost_round=int(model.split('_')[1]) if '_' in model else 300)
    return lambda Z: b.predict(Z)
def run(p, model='ridge', keys=None, step=2190, stride=6, spans=(1,24,72,168), hist=33332, verbose=False):
    A,X,T,names=design(p,keys); n=len(T); st=max(4000,n-hist); K=A.shape[-1]
    P=np.full((n,20),np.nan)
    for s in range(st,n,step):
        e=min(n,s+step); tr=np.arange(1000,s-130,stride)   # target needs ~120h future -> drop last 130 rows before s
        f=fit(A[tr].reshape(-1,K), T[tr].reshape(-1), model)
        P[s:e]=f(A[s:e].reshape(-1,K)).reshape(e-s,20)
        if verbose: print(' block',s,flush=True)
    ic=np.nanmean(csc(P[st:n-130],T[st:n-130]))
    out=dict(file=p,ic=round(ic,4))
    for sp in spans:
        S=ewm(np.nan_to_num(P[st:]),sp); r,g,c=pnl(S,X[st:]); out[f'sh{sp}']=round(r.mean()/r.std(),4); out[f'g{sp}']=round(g.mean()/g.std(),4)
    return out,P
if __name__=='__main__':
    model=sys.argv[1]; files=[int(x) for x in sys.argv[2].split(',')]
    for p in files:
        t=time.time(); o,P=run(p,model); np.save(f'cache/wfP_{model}_{p:03d}.npy',P); print(o,f'{time.time()-t:.0f}s',flush=True)
