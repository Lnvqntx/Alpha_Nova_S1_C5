import sys; sys.path.insert(0,'research')
import numpy as np, lightgbm as lgb
from fastfull import ewm_np
from harness import pnl
robust=['F3m4n','F2m4','F1m3','f5','F6','F6z','beta','r_m1v','r_m2','absf5','volr','mkt_corr','vol720']
def run(per, model='ridge', span=336, lam=1.0, step=744*3):
    Z=np.load(f'cache/fb_{per:03d}.npz'); X=Z['X']; T=Z['T']; n=len(X); st=max(6000,n-34000)
    Xs=np.stack([ewm_np(Z[k].astype(float),span) for k in robust],-1)
    out=np.zeros(T.shape)
    for s in range(st,n,step):
        A=Xs[600:s:3].reshape(-1,len(robust)); y=T[600:s:3].reshape(-1); ok=np.isfinite(y)
        if model=='ridge':
            w=np.linalg.solve(A[ok].T@A[ok]+lam*ok.sum()*1e-3*np.eye(len(robust)),A[ok].T@y[ok]); out[s:s+step]=Xs[s:s+step]@w
        else:
            m=lgb.train(dict(objective='regression',learning_rate=0.05,num_leaves=4,min_data_in_leaf=5000,lambda_l2=10,feature_fraction=0.8,bagging_fraction=0.5,bagging_freq=1,verbose=-1,num_threads=2),lgb.Dataset(A[ok],y[ok]),60)
            out[s:s+step]=m.predict(Xs[s:s+step].reshape(-1,len(robust))).reshape(-1,20)
    out=out-out.mean(1,keepdims=True); r,g,c=pnl(out[st:],X[st:]); return round(r.mean()/r.std(),4)
for model in ['ridge','gbm']:
    print(model, [run(p,model) for p in (16,24,31)], flush=True)
