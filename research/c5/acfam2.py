import numpy as np
from lib import ewm, rk, dm, lag, base
def acfam2(F):
    B=base(F); r=B['r36']; m=r.mean(1,keepdims=True); ri=r-m; L={}
    for W in (168,336,720):
        v=ewm(r*r,W)+1e-14; vm=ewm(m*m,W)+1e-14
        L[f'acraw_{W}']=ewm(r*lag(r,36),W)/v
        L[f'xfollow_{W}']=ewm(ri*lag(m,36),W)/np.sqrt(v*vm)      # idio follows market's past
        L[f'xlead_{W}']=ewm(lag(ri,36)*m,W)/np.sqrt(v*vm)        # idio past leads market
        L[f'betaacm_{W}']=(ewm(ri*m,W)/vm)*(ewm(m*lag(m,36),W)/vm)  # idio beta x market autocorr
        L[f'acmm_{W}']=np.broadcast_to(ewm(m*lag(m,36),W)/vm,r.shape)*0+ewm(ri*m,W)/vm  # beta (control)
        L[f'acsign_{W}']=ewm(np.sign(r)*np.sign(lag(r,36)),W)
        for lg in (24,48,72):
            L[f'acraw_l{lg}_{W}']=ewm(r*lag(r,lg),W)/v
        L[f'acnorm_{W}']=ewm(r*lag(r,36),W)/np.sqrt(v*ewm(lag(r,36)**2,W)+1e-28)
        L[f'cov36_{W}']=ewm(r*lag(r,36),W)                       # unnormalised
    return L
