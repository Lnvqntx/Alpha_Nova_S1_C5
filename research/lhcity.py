"""Long-history gauge-fixed trajectories via reconstructed gauge g_t = H(O t_t) O.
lh_gf(P, per): P (n_rows x 20) predictions aligned to file rows (NaN where absent) -> gf (n x 19), valid mask."""
import numpy as np, sys; sys.path.insert(0,'research')
from harness import load
e0=np.zeros(19); e0[0]=1
_O={}
def O(per):
    if per not in _O: _O[per]=np.load(f'cache/O_{per:03d}.npy')
    return _O[per]
def lh_gf(P, per, lag=True):
    """Site convention (city_tools): gf from predictions P(i) paired with gauge at row i (row i gauge = target at i).
    IC uses P(i-1)·T(i)? -> verified empirically by caller."""
    F,X,T,D=load(per); Oo=O(per)
    Td=T-T.mean(1,keepdims=True); nt=np.linalg.norm(Td,axis=1)
    ok=(nt>1e-9)&np.all(np.isfinite(P),1)
    tt=np.zeros_like(Td); tt[ok]=Td[ok]/nt[ok,None]
    a=tt@Oo.T                                   # (n,19) target in reduced coords (unit)
    Pd=P-np.nanmean(P,1,keepdims=True); Pd=np.nan_to_num(Pd)
    b=Pd@Oo.T                                   # prediction in reduced coords
    # H(a) b = b - 2 u (u.b), u=(a-e0)/|a-e0|
    u=a-e0; nu=np.linalg.norm(u,axis=1,keepdims=True); u=np.where(nu>1e-12,u/np.where(nu>0,nu,1),0)
    hb=b-2*u*(u*b).sum(1,keepdims=True)
    nr=np.linalg.norm(hb,axis=1,keepdims=True); ok&=nr[:,0]>1e-12
    gf=np.where(ok[:,None],hb/np.where(nr>0,nr,1),0)
    return gf, ok
