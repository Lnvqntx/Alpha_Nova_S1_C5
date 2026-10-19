import sys, numpy as np; sys.path.insert(0,'research/c5')
import crowd5; from clus import CL, cl, blend, vt, disp; from lib import rk, ewm, dm
from gen import gen, pc1abs
CL['T2']=(['acsign_720','acsignlo_720','acsignhi_720','acsign_336','cov36_336','acsign_hilo_720','acsign2_720'],1)
CL['X2']=(['xlead_720','xfollow_336','xfollowS_720','xlead72_720','xleadS_720','xfollowlo_336'],1)
D=crowd5.defs(); G=gen()
BASIS={'small':['beta36_168@72','fund@72','fund@1000','vol@72','mom14@72','mom30@336','r36v@336','f5@336','T2','X2'],
       'big':['beta36_168@72','fund@72','fund@1000','vol@72','vol@1000','mom14@72','mom30@336','mom3@72','mom90@1000','r36v@336',
              'f5@336','f5@1000','kurt@1000','skew@336','Z2000_fund@168','T2','X2']}
def bfun(n):
    if n in ('T2','X2'): return lambda L: ewm(rk(cl(n)(L)),24)
    return D[n]
def project_out(S, Bs):
    """per-row residual of S after least-squares on basis columns (all demeaned)."""
    S=dm(S); B=np.stack([dm(b) for b in Bs],-1)                    # (T,N,K)
    BtB=np.einsum('tnk,tnl->tkl',B,B)+1e-9*np.eye(B.shape[-1]); Bts=np.einsum('tnk,tn->tk',B,S)
    beta=np.linalg.solve(BtB,Bts[...,None])[...,0]
    return S-np.einsum('tnk,tk->tn',B,beta)
def orth_sig(core_fn, basis='small', frac=1.0, span=24):
    def f(L):
        S=ewm(core_fn(L),span)
        Bs=[bfun(n)(L) for n in BASIS[basis]]
        R=project_out(S,Bs); return (1-frac)*dm(S)+frac*R
    return f
