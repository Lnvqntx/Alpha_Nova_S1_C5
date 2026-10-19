"""C5 feature library. All transforms causal (use rows <= t only), finite look-back via EWM (no row-position anchors
beyond EWM warm-up, which fades)."""
import numpy as np, pandas as pd
def ewm(a, s): return a if s <= 1 else pd.DataFrame(a).ewm(span=s, adjust=True, min_periods=1).mean().values
def rk(a):
    a = np.where(np.isfinite(a), a, 0.0); n = a.shape[1]
    r = pd.DataFrame(a).rank(axis=1, method='average').values - 1
    return (r - (n - 1) / 2) / ((n - 1) / 2)
def dm(a): return a - a.mean(1, keepdims=True)
def lag(a, l):
    o = np.zeros_like(a)
    if 0 < l < len(a): o[l:] = a[:len(a) - l]
    elif l == 0: o = a.copy()
    return o
def s36(f1, m): return sum(lag(f1, 36 * j) for j in range(m))
def tsz(x, s):
    m = ewm(x, s); return (x - m) / np.sqrt(ewm((x - m) ** 2, s) + 1e-14)
def base(F):
    g = {i + 1: np.nan_to_num(F[i].astype(np.float64)) for i in range(6)}
    B = {'r36': g[1], 'hi': g[3], 'lo': g[4], 'f5': np.sign(g[5]) * np.log1p(np.abs(g[5])), 'fund': g[6]}
    d1 = np.diff(g[1], axis=0, prepend=g[1][:1]); B['d1'] = d1
    B['vol'] = np.sqrt(ewm(d1 * d1, 168)) + 1e-8
    B['rng'] = g[3] - g[4]; B['up'] = g[3] - g[1]; B['dn'] = g[1] - g[4]
    B['mkt'] = g[1].mean(1, keepdims=True)
    return B
def library(F):
    B = base(F); L = {}
    r = B['r36']; vol = B['vol']
    for m in (1, 3, 7, 14, 30, 60, 90):            # past returns over m*36h
        L[f'mom{m}'] = s36(r, m)
        L[f'momv{m}'] = s36(r, m) / (vol * np.sqrt(36 * m))
    for k in ('rng', 'up', 'dn', 'hi', 'lo'):
        for sp in (1, 72, 336, 1000):
            L[f'{k}@{sp}'] = ewm(B[k] / vol, sp)
    for sp in (1, 24, 168, 720):
        L[f'f5@{sp}'] = ewm(B['f5'], sp); L[f'absf5@{sp}'] = ewm(np.abs(B['f5']), sp)
    for sp in (1, 168, 720, 2000):
        L[f'fund@{sp}'] = ewm(B['fund'], sp)
    for w in (168, 720, 2000):
        L[f'zfund{w}'] = tsz(B['fund'], w); L[f'zf5{w}'] = tsz(ewm(B['f5'], 24), w)
        L[f'zvol{w}'] = tsz(vol, w); L[f'zrng{w}'] = tsz(ewm(B['rng'], 24), w)
    for sp in (168, 720, 2000): L[f'vol@{sp}'] = np.sqrt(ewm(B['d1'] ** 2, sp))
    mk = np.diff(B['mkt'], axis=0, prepend=B['mkt'][:1])
    for sp in (720, 2000):
        cov = ewm(dm(B['d1']) * mk, sp); L[f'beta{sp}'] = cov / (ewm(mk * mk, sp) + 1e-14)
        L[f'corrmkt{sp}'] = cov / np.sqrt(ewm(dm(B['d1']) ** 2, sp) * ewm(mk * mk, sp) + 1e-14)
    d = B['d1']
    for sp in (720, 2000):
        m2 = ewm(d * d, sp); m3 = ewm(d ** 3, sp); m4 = ewm(d ** 4, sp)
        L[f'skew{sp}'] = m3 / (m2 ** 1.5 + 1e-14); L[f'kurt{sp}'] = m4 / (m2 ** 2 + 1e-14)
        L[f'ac1_{sp}'] = ewm(d * lag(d, 1), sp) / (m2 + 1e-14)
        L[f'ac36_{sp}'] = ewm(r * lag(r, 36), sp) / (ewm(r * r, sp) + 1e-14)
    L['fund_x_mom'] = rk(B['fund']) * rk(s36(r, 7)); L['vol_x_mom'] = rk(vol) * rk(s36(r, 7))
    return L
