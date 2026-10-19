"""Candidate component library on validation windows (+burn-in history), saved to cache/lib2_{p}.npz."""
import sys; sys.path.insert(0,'research')
import numpy as np, pandas as pd
from harness import load, nval
BURN=800
def rank(a):
    n=a.shape[1]; a=np.where(np.isfinite(a),a,0.0)
    r=pd.DataFrame(a).rank(axis=1,method='average').values-1; return (r-(n-1)/2)/((n-1)/2)
def ewm(a,span): return pd.DataFrame(a).ewm(span=span,min_periods=1).mean().values
def lag(a,l):
    o=np.full(a.shape,np.nan)
    if l<len(a): o[l:]=a[:len(a)-l]
    return o
def s36(f1,m):
    s=np.zeros_like(f1)
    for j in range(m): s=s+np.nan_to_num(lag(f1,36*j))
    return s
def eigbasis(f1,win=720):
    T,N=f1.shape; d=f1-f1.mean(1,keepdims=True)
    c1=np.vstack([np.zeros((1,N)),np.cumsum(d,0)]); c2=np.concatenate([np.zeros((1,N,N)),np.cumsum(d[:,:,None]*d[:,None,:],0)])
    idx=np.arange(1,T+1); lo=np.maximum(idx-win,0); m=(idx-lo).astype(float)
    s1=c1[idx]-c1[lo]; s2=c2[idx]-c2[lo]; mu=s1/m[:,None]
    cov=(s2-m[:,None,None]*mu[:,:,None]*mu[:,None,:])/np.maximum(m-1,1)[:,None,None]
    w,v=np.linalg.eigh(cov); return v, m>=120
def hedge(M,V,ok,k):
    d=M-M.mean(1,keepdims=True)
    if k==0: return d
    B=V[:,:,-k:]; r=d-np.einsum('tnk,tk->tn',B,np.einsum('tnk,tn->tk',B,d)); return np.where(ok[:,None],r,d)
def charhedge(M,X):
    """cross-sectional OLS residual of M on characteristic matrix X (T,N,c) incl. intercept"""
    d=M-M.mean(1,keepdims=True); Xc=X-X.mean(1,keepdims=True)
    XtX=np.einsum('tnc,tnd->tcd',Xc,Xc)+1e-9*np.eye(Xc.shape[-1]); Xty=np.einsum('tnc,tn->tc',Xc,d)
    b=np.linalg.solve(XtX,Xty[...,None])[...,0]; return d-np.einsum('tnc,tc->tn',Xc,b)
def build(F, lo):
    f1=np.nan_to_num(F[0]); f6=np.nan_to_num(F[5]); f5=np.sign(F[4])*np.log1p(np.abs(np.nan_to_num(F[4])))
    sl=slice(lo,None)
    V,ok=eigbasis(f1[: ]); V=V[sl]; ok=ok[sl]
    d1=np.diff(f1,axis=0,prepend=f1[:1]); vol=np.sqrt(ewm(d1*d1,168)).clip(1e-8)
    M={'m1':f1,'m2':s36(f1,2),'m3':s36(f1,3),'m7':s36(f1,7),'m1v':f1/vol,'m14':s36(f1,14)}
    out={}
    for nm,a in M.items():
        a=a[sl]
        for k in [0,2,4,6,8,10,12,14]:
            out[f'{nm}_k{k}']=rank(-hedge(a,V,ok,k))
    # characteristic hedges: market beta (rolling), vol, funding, F5
    mk=f1.mean(1,keepdims=True); dm_=f1-mk
    beta=ewm(dm_*(mk-mk.mean()),720)/ (ewm((mk-mk.mean())**2,720)+1e-12)
    X=np.stack([beta[sl],rank(vol[sl]),rank(ewm(f6,72)[sl]),rank(ewm(f5,72)[sl])],-1)
    for nm in ['m2','m3','m1v']:
        out[f'{nm}_ch']=rank(-charhedge(M[nm][sl],X))
        out[f'{nm}_k6ch']=rank(-charhedge(hedge(M[nm][sl],V,ok,6),X))
    out['F6e']=rank(ewm(f6,72)[sl]); out['nF5']=rank(-ewm(f5,72)[sl]); out['vol']=rank(vol[sl]); out['mom1080']=rank(s36(f1,30)[sl])
    out['F3m4']=rank((F[2]-F[3])[sl]); out['dF6']=rank((f6-np.nan_to_num(lag(f6,168)))[sl])
    return out
if __name__=='__main__':
    import os
    for p in range(1,32):
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n); lo=n-v-BURN
        o=build(F[:, :n], lo)
        np.savez_compressed(f'cache/lib2_{p:03d}.npz', X=X[n-v:], T=T[n-v:], **{k:a.astype(np.float32) for k,a in o.items()})
        print(p,end=' ',flush=True)
