import numpy as np
from lib import ewm, rk, dm, lag, s36
from scipy.signal import lfilter
def ewm3(a, span):
    w=1-2/(span+1); num=lfilter([1.0],[1.0,-w],a,axis=0); den=lfilter([1.0],[1.0,-w],np.ones(a.shape[0]),axis=0)
    return num/den.reshape((-1,)+(1,)*(a.ndim-1))
def pair_feats(L, W=720, lagh=36):
    if hasattr(L,'_pair') and L._pair[0]==(W,lagh): return L._pair[1]
    r=L.B['r36']; ri=dm(r); vol=np.sqrt(ewm(ri*ri,W))+1e-9; z=(ri/vol).astype(np.float32)
    zl=lag(z,lagh)
    C=ewm3((z[:,:,None]*zl[:,None,:]).astype(np.float32),W)            # C[t,i,j] = corr(z_i(t), z_j(t-lag))
    S=ewm3((z[:,:,None]*z[:,None,:]).astype(np.float32),W)             # contemporaneous corr
    n=r.shape[1]; off=1-np.eye(n,dtype=np.float32)
    out={}
    out['netlead']=np.einsum('tij,tj->ti',C*off,z)                     # predicted from others' current moves via lagged links
    out['netlead_self']=np.einsum('tij,tj->ti',C,z)
    m14=s36(ri,14); m14=m14/(np.sqrt(ewm(m14*m14,W))+1e-9)
    m3=s36(ri,3); m3=m3/(np.sqrt(ewm(m3*m3,W))+1e-9)
    Sn=np.clip(S,0,None)*off; den=Sn.sum(2)+1e-6
    out['peer_mom14']=np.einsum('tij,tj->ti',Sn,m14)/den
    out['peer_mom3']=np.einsum('tij,tj->ti',Sn,m3)/den
    out['peer_gap3']=out['peer_mom3']-m3                               # peers moved more than me -> catch-up
    out['peer_gap14']=out['peer_mom14']-m14
    out['avgcorr']=(S*off).sum(2)/(n-1)
    L._pair=((W,lagh),out); return out
