"""Lazy feature dict: features computed on first access, float32 cache."""
import numpy as np
from lib import ewm, rk, dm, lag, base, s36, tsz
class Lazy(dict):
    def __init__(self, F):
        super().__init__(); self.F=F; self._b=None
    @property
    def B(self):
        if self._b is None: self._b=base(self.F)
        return self._b
    def __missing__(self, k):
        v=self.compute(k).astype(np.float32); self[k]=v; return v
    def compute(self, k):
        B=self.B; r=B['r36']; m=r.mean(1,keepdims=True); ri=r-m
        name,_,arg=k.rpartition('_'); W=int(arg) if arg.isdigit() else None
        if name=='acsign': return ewm(np.sign(r)*np.sign(lag(r,36)),W)
        if name=='acraw': return ewm(r*lag(r,36),W)/(ewm(r*r,W)+1e-14)
        if name=='cov36': return ewm(r*lag(r,36),W)
        if name=='beta36': return ewm(ri*m,W)/(ewm(m*m,W)+1e-14)
        if name=='xlead': return ewm(lag(ri,36)*m,W)/np.sqrt((ewm(r*r,W)+1e-14)*(ewm(m*m,W)+1e-14))
        if name=='xfollow': return ewm(ri*lag(m,36),W)/np.sqrt((ewm(r*r,W)+1e-14)*(ewm(m*m,W)+1e-14))
        if name=='mom': return s36(r,W)
        if name=='kurt':
            d=B['d1']; m2=ewm(d*d,W); return ewm(d**4,W)/(m2**2+1e-14)
        if name=='skew':
            d=B['d1']; m2=ewm(d*d,W); return ewm(d**3,W)/(m2**1.5+1e-14)
        if name=='lo': return ewm(B['lo']/B['vol'],W)
        if name=='hi': return ewm(B['hi']/B['vol'],W)
        if name=='fund': return ewm(B['fund'],W)
        if name=='f5': return ewm(B['f5'],W)
        if name=='vol': return np.sqrt(ewm(B['d1']**2,W))
        if name=='rng': return ewm(B['rng']/B['vol'],W)
        raise KeyError(k)
