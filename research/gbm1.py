import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np, lightgbm as lgb, os
def slog(a): return np.sign(a)*np.log1p(np.abs(a))
def d1(F): return np.diff(F[0],axis=0,prepend=F[0][:1])
def feats(F):
    v=np.sqrt(ewm(d1(F)**2,168)); f5=ewm(slog(F[4]),24)
    disp=np.repeat(np.log(dm(F[0]).std(1,keepdims=True)+1e-9),20,1)
    mkt=np.repeat(F[0].mean(1,keepdims=True),20,1)
    L=[rank(F[0]),rank(mom(F[0],3)),rank(mom(F[0],7)),rank(mom(F[0],20)),rank(f5),rank(F[5]),rank(v),rank(F[2]-F[3]),
       rank(lagged(F[0],36)), disp, mkt, rank(F[0]/v.clip(1e-6))]
    return np.stack(L,-1)
def getZ(p):
    fn=f'cache/Zg_{p:03d}.npy'
    if os.path.exists(fn): return np.load(fn)
    F,X,T,D=load(p); Z=feats(F); np.save(fn,Z); return Z
def run(params, rounds, span=72, periods=range(1,32), L=None):
    R=[]
    for p in periods:
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n); Z=getZ(p)
        lo=600 if L is None else max(600,n-v-L)
        A=Z[lo:n-v].reshape(-1,Z.shape[-1]); y=T[lo:n-v].reshape(-1)
        m=lgb.train(params, lgb.Dataset(A,y), rounds)
        S=m.predict(Z[n-v-300:].reshape(-1,Z.shape[-1])).reshape(-1,20)
        S=ewm(dm(S),span)[300:]
        R.append(pnl(S,X[n-v:])[0])
    r=np.concatenate(R); per=np.array([x.mean()/x.std() for x in R]); return round(r.mean()/r.std(),4), round((per>0).mean(),2)
if __name__=='__main__':
    for p in range(1,32): getZ(p)
    base=dict(objective='regression',learning_rate=0.05,num_leaves=4,min_data_in_leaf=2000,lambda_l2=10,feature_fraction=0.8,bagging_fraction=0.7,bagging_freq=1,verbose=-1,num_threads=8)
    for nl,r in [(4,50),(4,150),(8,100),(16,100)]:
        print(nl,r, run({**base,'num_leaves':nl},r), flush=True)
