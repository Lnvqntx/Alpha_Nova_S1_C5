"""Fast screening harness for v12 ideas.

A candidate is a function f(B) -> (T, N) causal signal, where B is a dict of base arrays computed
from the features only (no returns, no target). Two numbers per candidate:
  novelty : exact site-style global angle (gauge-fixed, 31 validation windows) to every simple
            one-feature crowd signal (cache/simple_sig_traj.pkl, both signs) and to v5.
  edge    : long-history net Sharpe on files 031/016/024/008 (start = n-34000, like the test proxy),
            plus the validation-window Sharpe.
Usage: import h12; h12.screen({'name': fn, ...})
"""
import sys, os, pickle, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'research')
from city_tools import compute_gauge_fixed
from harness import pnl

EDGE_FILES = ['031', '016', '024', '008']
WARM = 3500


def ewm(a, s):
    return a if s <= 1 else pd.DataFrame(a).ewm(span=s, adjust=True, min_periods=1).mean().values


def rk(a):
    a = np.where(np.isfinite(a), a, 0.0); n = a.shape[1]
    r = pd.DataFrame(a).rank(axis=1, method='average').values - 1
    return (r - (n - 1) / 2) / ((n - 1) / 2)


def dm(a):
    return a - a.mean(1, keepdims=True)


def lag(a, l):
    o = np.zeros_like(a)
    if l < len(a): o[l:] = a[:len(a) - l]
    return o


def s36(f1, m):
    return sum(lag(f1, 36 * j) for j in range(m))


def factor_basis(f1, win=720, min_rows=120):
    T, N = f1.shape
    d = f1 - f1.mean(1, keepdims=True)
    c1 = np.vstack([np.zeros((1, N)), np.cumsum(d, 0)])
    c2 = np.concatenate([np.zeros((1, N, N)), np.cumsum(d[:, :, None] * d[:, None, :], 0)])
    idx = np.arange(1, T + 1); lo = np.maximum(idx - win, 0); m = (idx - lo).astype(float)
    s1 = c1[idx] - c1[lo]; s2 = c2[idx] - c2[lo]; mu = s1 / m[:, None]
    cov = (s2 - m[:, None, None] * mu[:, :, None] * mu[:, None, :]) / np.maximum(m - 1, 1)[:, None, None]
    _, vec = np.linalg.eigh(cov)
    return vec, m >= min_rows


def hedge(M, V, ok, k):
    d = dm(M); B = V[:, :, -k:]
    r = d - np.einsum('tnk,tk->tn', B, np.einsum('tnk,tn->tk', B, d))
    return np.where(ok[:, None], r, d)


def bases(F, with_pca=True):
    """F: (6, T, N) raw features -> dict of base arrays."""
    g = {i + 1: np.nan_to_num(F[i].astype(float)) for i in range(6)}
    B = {f'f{i}': g[i] for i in g}
    B['f5s'] = np.sign(g[5]) * np.log1p(np.abs(g[5]))
    d1 = np.diff(g[1], axis=0, prepend=g[1][:1]); B['d1'] = d1
    B['vol'] = np.sqrt(ewm(d1 * d1, 168)) + 1e-8
    B['mkt'] = g[1].mean(1, keepdims=True)
    if with_pca:
        B['V'], B['ok'] = factor_basis(g[1])
    return B


# ----------------------------------------------------------------- data (lazy, cached in memory)
_VAL = None; _EDGE = None; _CROWD = None; _V5 = None


def _load_val():
    global _VAL
    if _VAL is None:
        _VAL = []
        for p in range(1, 32):
            z = np.load(f'cache/{p:03d}.npz'); F, X = z['F'], z['X']; n = X.shape[0]; nv = min(800, int(.2 * n))
            st = max(0, n - nv - WARM)
            gm = np.load(f'data/train/gauge/{p:03d}.small.gauge.npy')
            _VAL.append(dict(B=bases(F[:, st:]), X=X[n - nv:], nv=nv, gm=gm))
    return _VAL


def _load_edge():
    global _EDGE
    if _EDGE is None:
        _EDGE = {}
        for p in EDGE_FILES:
            z = np.load(f'cache/{p}.npz'); F, X = z['F'], z['X']; n = X.shape[0]
            st = max(6000, n - 34000); w0 = max(0, st - WARM)
            _EDGE[p] = dict(B=bases(F[:, w0:]), X=X[st:], off=st - w0)
    return _EDGE


def _crowd():
    global _CROWD, _V5
    if _CROWD is None:
        _CROWD = pickle.load(open('cache/crowd_all.pkl', 'rb'))   # simple + target-fitted + own-history z crowd
        _V5 = np.load('cache/gf_v5.npy')
    return _CROWD, _V5


def traj(fn):
    """gauge-fixed val-window trajectory (24800, 19) + val Sharpe."""
    G = []; R = []
    for w in _load_val():
        S = fn(w['B'])[-w['nv']:]; S = dm(np.nan_to_num(S))
        G.append(compute_gauge_fixed(S[:len(w['gm'])], w['gm'][:len(S)]))
        R.append(pnl(S, w['X'])[0])
    r = np.concatenate(R)
    return np.concatenate(G), r.mean() / r.std()


def angles(gf):
    crowd, v5 = _crowd()
    out = {k: float(np.degrees(np.arccos(min(1.0, abs((gf * X).sum(1).mean()))))) for k, X in crowd.items()}
    near = min(out, key=out.get)
    a5 = float(np.degrees(np.arccos(np.clip((gf * v5).sum(1).mean(), -1, 1))))
    return out[near], near, a5


def edge(fn):
    res = {}
    for p, e in _load_edge().items():
        S = fn(e['B'])[e['off']:]
        r, g, _ = pnl(S, e['X']); res[p] = r.mean() / r.std(); res['g' + p] = g.mean() / g.std()
    return res


def screen(cands, show=True):
    rows = []
    for name, fn in cands.items():
        gf, vsh = traj(fn); amin, near, a5 = angles(gf); ed = edge(fn)
        rows.append(dict(name=name, crowd_min=round(amin, 1), nearest=near, v5=round(a5, 1), val=round(vsh, 4),
                         **{f'e{p}': round(ed[p], 4) for p in EDGE_FILES},
                         emean=round(np.mean([ed[p] for p in EDGE_FILES[:3]]), 4),
                         gmean=round(np.mean([ed['g' + p] for p in EDGE_FILES[:3]]), 4)))
        if show:
            print(pd.DataFrame([rows[-1]]).to_string(index=False, header=len(rows) == 1), flush=True)
    return pd.DataFrame(rows)
