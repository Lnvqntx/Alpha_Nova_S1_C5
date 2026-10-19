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
        hi,lo=B['hi'],B['lo']; d=B['d1']; f5=B['f5']; fu=B['fund']; vol=B['vol']
        if name=='acsignhi': return ewm(np.sign(hi)*np.sign(lag(hi,36)),W)
        if name=='acsignlo': return ewm(np.sign(lo)*np.sign(lag(lo,36)),W)
        if name=='acsign72': return ewm(np.sign(r)*np.sign(lag(r,72)),W)
        if name=='acsignidio': return ewm(np.sign(ri)*np.sign(lag(ri,36)),W)
        if name=='acsignmkt': s=np.sign(r)*np.sign(lag(m,36)); return ewm(s,W)
        if name=='skew36': m2=ewm(r*r,W); return ewm(r**3,W)/(m2**1.5+1e-14)
        if name=='kurt36': m2=ewm(r*r,W); return ewm(r**4,W)/(m2**2+1e-14)
        if name=='semiv': return ewm(np.minimum(d,0)**2,W)/(ewm(d*d,W)+1e-14)
        if name=='flowret': return ewm(lag(f5,1)*d,W)/np.sqrt(ewm(f5*f5,W)*ewm(d*d,W)+1e-14)
        if name=='flowac': return ewm(f5*lag(f5,24),W)/(ewm(f5*f5,W)+1e-14)
        if name=='fundret': return ewm(dm(fu)*dm(r),W)/np.sqrt(ewm(dm(fu)**2,W)*ewm(dm(r)**2,W)+1e-14)
        if name=='rngac': x=B['rng']-ewm(B['rng'],2000); return ewm(x*lag(x,36),W)/(ewm(x*x,W)+1e-14)
        if name=='volvol': return np.sqrt(ewm((np.log(vol)-ewm(np.log(vol),W))**2,W))
        if name=='corrmkt': md=d.mean(1,keepdims=True); return ewm(dm(d)*md,W)/np.sqrt(ewm(dm(d)**2,W)*ewm(md*md,W)+1e-14)
        if name=='ivol': md=d.mean(1,keepdims=True); b=ewm(d*md,W)/(ewm(md*md,W)+1e-14); e=d-b*md; return np.sqrt(ewm(e*e,W))
        if name=='dd': return B['r36']*0+ (s36(r,20)-np.maximum.accumulate(s36(r,20)*0)) if False else -ewm(np.maximum(-s36(r,1),0),W)
        if name=='hilo': return ewm((hi+lo-2*r)/vol,W)
        if name=='beta36hi': mh=hi.mean(1,keepdims=True); return ewm((hi-mh)*mh,W)/(ewm(mh*mh,W)+1e-14)
        if name=='acsign72b': r72=r+lag(r,36); return ewm(np.sign(r72)*np.sign(lag(r72,72)),W)
        if name=='acsign108b': r108=r+lag(r,36)+lag(r,72); return ewm(np.sign(r108)*np.sign(lag(r108,108)),W)
        if name=='acsign18': return ewm(np.sign(r)*np.sign(lag(r,18)),W)
        if name=='beta72': r72=r+lag(r,36); m72=r72.mean(1,keepdims=True); return ewm((r72-m72)*m72,W)/(ewm(m72*m72,W)+1e-14)
        if name=='er':      # efficiency ratio over W/36 blocks (unsigned trendiness)
            k_=max(2,W//36); num=np.abs(s36(r,k_)); den=sum(np.abs(lag(r,36*j)) for j in range(k_))+1e-12; return num/den
        if name=='erh':     # hourly-change efficiency over W hours (via d1 cumulative)
            c=np.cumsum(B['d1'],0); num=np.abs(c-lag(c,W)); den=np.cumsum(np.abs(B['d1']),0); den=den-lag(den,W)+1e-12; return num/den
        if name=='xfollow72': v=ewm(r*r,W)+1e-14; vm=ewm(m*m,W)+1e-14; return ewm(ri*lag(m,72),W)/np.sqrt(v*vm)
        if name=='xlead72': v=ewm(r*r,W)+1e-14; vm=ewm(m*m,W)+1e-14; return ewm(lag(ri,72)*m,W)/np.sqrt(v*vm)
        if name=='xfollow18': v=ewm(r*r,W)+1e-14; vm=ewm(m*m,W)+1e-14; return ewm(ri*lag(m,18),W)/np.sqrt(v*vm)
        if name=='xfollowS': return ewm(np.sign(ri)*np.sign(lag(m,36)),W)
        if name=='xleadS': return ewm(np.sign(lag(ri,36))*np.sign(m),W)
        if name=='xfollowhi': mh=hi.mean(1,keepdims=True); return ewm((hi-mh)*lag(mh,36),W)/np.sqrt((ewm((hi-mh)**2,W)+1e-14)*(ewm(mh*mh,W)+1e-14))
        if name=='xfollowlo': ml=lo.mean(1,keepdims=True); return ewm((lo-ml)*lag(ml,36),W)/np.sqrt((ewm((lo-ml)**2,W)+1e-14)*(ewm(ml*ml,W)+1e-14))
        if name=='acsign_hilo': return ewm(np.sign(hi)*np.sign(lag(lo,36))+np.sign(lo)*np.sign(lag(hi,36)),W)
        if name=='acsign2': r72=r+lag(r,36); return ewm(np.sign(r)*np.sign(lag(r72,36)),W)
        if name in ('upbeta','dnbeta','betaasym','coskew','cokurt'):
            mp=np.maximum(m,0); mn=np.minimum(m,0)
            up=ewm(ri*mp,W)/(ewm(mp*mp,W)+1e-14); dn=ewm(ri*mn,W)/(ewm(mn*mn,W)+1e-14)
            if name=='upbeta': return up
            if name=='dnbeta': return dn
            if name=='betaasym': return up-dn
            vm=ewm(m*m,W)+1e-14
            if name=='coskew': return ewm(ri*m*m,W)/(np.sqrt(ewm(ri*ri,W)+1e-14)*vm)
            return ewm(ri*m**3,W)/(np.sqrt(ewm(ri*ri,W)+1e-14)*vm**1.5)
        if name=='idiovol36': b=ewm(ri*m,W)/(ewm(m*m,W)+1e-14); e_=ri-b*m; return np.sqrt(ewm(e_*e_,W))
        if name=='r2mkt': b=ewm(ri*m,W)/(ewm(m*m,W)+1e-14); return (b*b*ewm(m*m,W))/(ewm(r*r,W)+1e-14)
        if name=='maxret': return ewm(np.maximum(r,0)**2,W)/(ewm(r*r,W)+1e-14)
        if name=='fundchg': return B['fund']-ewm(B['fund'],W)
        if name=='flowtrend': return ewm(B['f5'],W)-ewm(B['f5'],4*W)
        if name=='flowprice': return ewm(rk(B['f5'])*-rk(r),W)
        if name in ('gap','gapabs','gapcum','gapvol','gapcorr','gapsign','gapz'):
            f2=np.nan_to_num(self.F[1].astype(np.float64)); g=f2-lag(r,1); g[0]=0
            if name=='gap': return ewm(g,W)
            if name=='gapabs': return ewm(np.abs(g),W)/(vol+1e-12)
            if name=='gapcum': return ewm(g/(vol+1e-12),W)
            if name=='gapvol': return np.sqrt(ewm(g*g,W))/(vol+1e-12)
            if name=='gapsign': return ewm(np.sign(g),W)
            if name=='gapz': return tsz(ewm(g,24),W)
            return ewm(g*B['d1'],W)/np.sqrt(ewm(g*g,W)*ewm(B['d1']**2,W)+1e-18)
        raise KeyError(k)
