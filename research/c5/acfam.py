import numpy as np
from lib import ewm, rk, dm, lag, base, s36
def acfam(F):
    B=base(F); r=B['r36']; L={}
    ri=dm(r)                                   # idiosyncratic (xs-demeaned) 36h return
    for nm,x in (('raw',r),('idio',ri)):
        for W in (336,720,2000):
            v=ewm(x*x,W)+1e-14
            for k in (1,2,3,4):
                rho=ewm(x*lag(x,36*k),W)/v
                L[f'ac{k}_{nm}_{W}']=rho
            rho1=L[f'ac1_{nm}_{W}']
            L[f'ar1_{nm}_{W}']=rho1*x/np.sqrt(v)                          # AR(1) forecast, vol-normalised
            L[f'ar3_{nm}_{W}']=sum(L[f'ac{k}_{nm}_{W}']*lag(x,36*(k-1)) for k in (1,2,3))/np.sqrt(v)
            L[f'vr_{nm}_{W}']=ewm(s36(x,4)**2,W)/(4*v)                      # variance ratio (144h vs 36h)
    return L
