"""Wide candidate generator. Each entry: name -> f(L) raw (T,N) array (not ranked). Uses L.B base arrays."""
import numpy as np
from lib import ewm, rk, dm, lag, s36, tsz
eps=1e-14
def nc(a,b,W): return ewm(a*b,W)/np.sqrt((ewm(a*a,W)+eps)*(ewm(b*b,W)+eps))
def pcs(L, k=3, win=720):
    if not hasattr(L,'_pc'):
        import sys; sys.path.insert(0,'research'); from h12 import factor_basis
        V,ok=factor_basis(L.B['r36']); L._pc=(V[:,:,-k:],ok)
    return L._pc
def gen():
    G={}
    def add(n,f): G[n]=f
    for W in (168,720):
        # --- funding dynamics
        add(f'fundvol_{W}', lambda L,W=W: np.sqrt(ewm((L.B['fund']-ewm(L.B['fund'],W))**2,W)))
        add(f'fund_pricediv_{W}', lambda L,W=W: ewm(rk(L.B['fund'])*rk(-L.B['r36']),W))
        add(f'fund_ac_{W}', lambda L,W=W: nc(dm(L.B['fund'])-ewm(dm(L.B['fund']),2000), lag(dm(L.B['fund'])-ewm(dm(L.B['fund']),2000),24),W))
        add(f'fundsign_{W}', lambda L,W=W: ewm(np.sign(L.B['fund']),W))
        add(f'fund_retcorr_{W}', lambda L,W=W: nc(np.diff(L.B['fund'],axis=0,prepend=L.B['fund'][:1]), L.B['d1'],W))
        add(f'fund_x_beta_{W}', lambda L,W=W: rk(L.B['fund'])*rk(ewm(dm(L.B['r36'])*L.B['r36'].mean(1,keepdims=True),W)))
        # --- flow dynamics
        add(f'flowvol_{W}', lambda L,W=W: np.sqrt(ewm((L.B['f5']-ewm(L.B['f5'],W))**2,W)))
        add(f'flowsign_{W}', lambda L,W=W: ewm(np.sign(L.B['f5']),W))
        add(f'flow_imp_{W}', lambda L,W=W: nc(L.B['f5'],L.B['d1'],W))          # contemporaneous flow->price impact
        add(f'flow_skew_{W}', lambda L,W=W: ewm(L.B['f5']**3,W)/(ewm(L.B['f5']**2,W)**1.5+eps))
        add(f'flow_x_r_{W}', lambda L,W=W: ewm(rk(L.B['f5'])*rk(L.B['r36']),W))
        add(f'flowshare_{W}', lambda L,W=W: ewm(np.abs(L.B['f5']),W)/(ewm(np.abs(L.B['f5']).mean(1,keepdims=True),W)+eps))
        # --- range microstructure
        add(f'park_cc_{W}', lambda L,W=W: ewm(L.B['rng']**2,W)/(ewm(L.B['r36']**2,W)+eps))     # range vs close-to-close
        add(f'shadow_asym_{W}', lambda L,W=W: ewm((L.B['hi']-L.B['r36'])-(L.B['r36']-L.B['lo']),W)/(ewm(L.B['rng'],W)+eps))
        add(f'barpos_{W}', lambda L,W=W: ewm((L.B['r36']-L.B['lo'])/(L.B['rng']+1e-9),W))
        add(f'rngvol_{W}', lambda L,W=W: ewm(L.B['rng'],W)/(L.B['vol']+eps))
        add(f'hi_lo_corr_{W}', lambda L,W=W: nc(dm(L.B['hi']),dm(L.B['lo']),W))
        add(f'rng_mktcorr_{W}', lambda L,W=W: nc(dm(L.B['rng']),L.B['rng'].mean(1,keepdims=True)-ewm(L.B['rng'].mean(1,keepdims=True),2000),W))
        # --- style factor betas (PCA of 36h returns)
        for j in (1,2,3):
            add(f'pcbeta{j}_{W}', lambda L,W=W,j=j: (lambda V,ok: np.abs(ewm(V[:,:,-j]*np.sign(V[:,:1,-j]+1e-12),W)))(*pcs(L)))
        # --- jumps / tails
        add(f'jump_{W}', lambda L,W=W: ewm((np.abs(L.B['d1'])>3*L.B['vol']).astype(float),W))
        add(f'maxabs_{W}', lambda L,W=W: ewm(L.B['d1']**4,W)**0.25/(L.B['vol']+eps))
        add(f'upjump_{W}', lambda L,W=W: ewm((L.B['d1']>3*L.B['vol']).astype(float)-(L.B['d1']<-3*L.B['vol']).astype(float),W))
        # --- vol term structure / vol dynamics
        add(f'volratio_{W}', lambda L,W=W: np.sqrt(ewm(L.B['d1']**2,W//4)/(ewm(L.B['d1']**2,4*W)+eps)))
        add(f'volmkt_corr_{W}', lambda L,W=W: nc(np.log(L.B['vol'])-ewm(np.log(L.B['vol']),2000), np.log(L.B['vol']).mean(1,keepdims=True)-ewm(np.log(L.B['vol']).mean(1,keepdims=True),2000),W))
        add(f'lev_{W}', lambda L,W=W: nc(L.B['r36'], np.log(L.B['vol'])-lag(np.log(L.B['vol']),36),W))   # leverage effect
        # --- cross-sectional rank dynamics
        add(f'rankstab_{W}', lambda L,W=W: nc(rk(L.B['r36']),lag(rk(L.B['r36']),36),W))
        add(f'rankvol_{W}', lambda L,W=W: np.sqrt(ewm((rk(L.B['r36'])-ewm(rk(L.B['r36']),W))**2,W)))
        add(f'meanrank_{W}', lambda L,W=W: ewm(rk(L.B['r36']),W))
        add(f'centrality_{W}', lambda L,W=W: nc(dm(L.B['d1']),dm(L.B['d1']).mean(1,keepdims=True)*0+np.median(dm(L.B['d1']),1,keepdims=True),W))
    return G
def pc1abs(L, W=720, sp=168):
    """|loading| on the top eigenvector of the EWM covariance of xs-demeaned 36h moves (sign-free)."""
    from scipy.signal import lfilter
    r=L.B['r36']; d=dm(r); w=1-2/(W+1)
    C=lfilter([1.0],[1.0,-w],d[:,:,None]*d[:,None,:],axis=0); den=lfilter([1.0],[1.0,-w],np.ones(len(d)),axis=0)
    C=C/den[:,None,None]
    _,V=np.linalg.eigh(C); return ewm(np.abs(V[:,:,-1]),sp)
