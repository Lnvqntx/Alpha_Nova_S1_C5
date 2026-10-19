import numpy as np
def dm(a): return a-np.nanmean(a,1,keepdims=True)
def xsc_series(a,b):
    a=dm(a); b=dm(b); num=(a*b).sum(1); den=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    out=np.full(len(a),np.nan); ok=den>0; out[ok]=num[ok]/den[ok]; return out
def ic(a,b): return np.nanmean(xsc_series(a,b))
def sharpe(P,X,c=0.0005):
    P=dm(np.nan_to_num(P)); P=P/ (np.abs(P).sum(1,keepdims=True)+1e-12)  # unit gross per row? scorer doesn't normalize; keep raw option
    return _sh(P,X,c)
def _sh(P,X,c=0.0005):
    Pl=np.vstack([np.zeros((1,P.shape[1])),P[:-1]])
    g=(Pl*X).sum(1); Pl2=np.vstack([np.zeros((1,P.shape[1])),Pl[:-1]])
    to=np.abs(Pl-Pl2).sum(1); r=g-c*to; r[0]=0
    return r.mean()/r.std(), g.mean()/g.std(), (c*to).mean()/r.std()
def sharpe_raw(P,X,c=0.0005): return _sh(dm(np.nan_to_num(P)),X,c)
def csum_back(A,h):
    cs=np.vstack([np.zeros((1,A.shape[1])),np.cumsum(A,0)]); n=len(A); i=np.arange(n)
    return cs[i+1]-cs[np.maximum(i+1-h,0)]
def ewm(A,span):
    a=2/(span+1); out=np.empty_like(A,dtype=float); s=np.zeros(A.shape[1])
    for t in range(len(A)): s=(1-a)*s+a*A[t]; out[t]=s
    return out
def rank(A):
    r=A.argsort(1).argsort(1).astype(float); n=A.shape[1]; return (r-(n-1)/2)/((n-1)/2)
