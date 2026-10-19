import numpy as np
from lib import rk, ewm, dm
def avg(L,keys,sign=1): return sign*sum(rk(L[k]) for k in keys)/len(keys)
CL={
 'T':(['acsign_720','acsignlo_720','acsignhi_720','acsign_336','cov36_336'],1),
 'Tsmall':(['acsign_720'],1),
 'B':(['beta36_168','beta36_72','beta72_168','beta36hi_168'],1),
 'Bsmall':(['beta36_168'],1),
 'M':(['mom_14'],1),
 'M2':(['mom_14','mom_7','mom_30'],1),
 'K':(['kurt_2000'],-1),
 'K2':(['kurt_2000','kurt_720','kurt36_720'],-1),
 'X':(['xlead_720','xfollow_336'],1),
 'X2':(['xlead_720','xfollow_336','acsignmkt_720'],1),
}
def cl(name): keys,s=CL[name]; return lambda L: avg(L,keys,s)
def blend(names,w=None):
    w=w or [1]*len(names)
    return lambda L: sum(wi*rk(cl(n)(L)) for n,wi in zip(names,w))
def disp(L,W=168): d=L.B['d1']; return np.sqrt(ewm((dm(d)**2).mean(1,keepdims=True),W))+1e-9
def vt(fn,W=168):
    def f(L):
        s=1/disp(L,W); return fn(L)*np.clip(s/np.nanmedian(s),1/3,3)
    return f
