"""Low-capacity learned model on uncrowded inputs only (long-horizon returns raw + factor-hedged, vol regime,
dispersion, beta). Walk-forward: val windows = train on each period's training rows; long history = refit every
3 months on all rows before the block (expanding). Output EWM-smoothed. Compared under the validated crowd."""
import sys, numpy as np, pandas as pd, xgboost as xgb
sys.path.insert(0, 'research'); import h12
from h12 import *
from city_tools import compute_gauge_fixed
from harness import pnl

R = rk
PARAMS = {'objective': 'reg:squarederror', 'max_depth': 3, 'eta': 0.05, 'subsample': 0.7, 'colsample_bytree': 0.8,
          'min_child_weight': 2000, 'reg_lambda': 10.0, 'verbosity': 0, 'nthread': 4, 'seed': 3}
ROUNDS = 80


def design(B):
    f1, V, ok, d1 = B['f1'], B['V'], B['ok'], B['d1']
    cols = []
    for m in (7, 14, 30, 60):
        s = s36(f1, m); cols += [R(-s), R(-hedge(s, V, ok, 6))]
    vol = B['vol']; vol720 = np.sqrt(ewm(d1 * d1, 720)) + 1e-8
    cols += [R(vol / vol720), R(ewm(dm(d1) * d1.mean(1, keepdims=True), 720))]
    disp = np.sqrt(ewm((dm(d1) ** 2).mean(1, keepdims=True), 168))
    dz = (disp - ewm(disp, 2000)) / (np.sqrt(ewm((disp - ewm(disp, 2000)) ** 2, 2000)) + 1e-12)
    cols += [np.repeat(dz, f1.shape[1], 1)]
    return np.stack(cols, -1)


def fit(X, T, rows, stride=4):
    K = X.shape[-1]; A = X[rows][::stride].reshape(-1, K); y = T[rows][::stride].reshape(-1)
    okk = np.isfinite(y) & np.isfinite(A).all(1)
    return xgb.train(PARAMS, xgb.DMatrix(A[okk], label=y[okk]), num_boost_round=ROUNDS)


def pred(b, X):
    return dm(b.predict(xgb.DMatrix(X.reshape(-1, X.shape[-1]))).reshape(X.shape[:2]))


def run(span=600, blend=None):
    # validation windows (31 periods)
    G = []; RR = []
    for p in range(1, 32):
        z = np.load(f'cache/{p:03d}.npz'); F, X_, T = z['F'], z['X'], z['T']; n = T.shape[0]; nv = min(800, int(.2 * n))
        st = max(0, n - nv - 40000); B = bases(F[:, st:]); Xd = design(B); Tt = T[st:]; m = n - st - nv
        b = fit(Xd, Tt, slice(1500, m)); S = ewm(pred(b, Xd), span)
        if blend: S = dm(S) / (np.abs(dm(S)).mean() + 1e-12) + blend[0] * blend[1](B) / (np.abs(blend[1](B)).mean() + 1e-12)
        S = dm(S[-nv:])
        gm = np.load(f'data/train/gauge/{p:03d}.small.gauge.npy')
        G.append(compute_gauge_fixed(S[:len(gm)], gm[:len(S)])); RR.append(pnl(S, X_[n - nv:])[0])
    gf = np.concatenate(G); r = np.concatenate(RR)
    amin, near, a5 = angles(gf)
    # long history walk-forward
    ed = {}
    for p in EDGE_FILES:
        z = np.load(f'cache/{p}.npz'); F, X_, T = z['F'], z['X'], z['T']; n = T.shape[0]
        st = max(6000, n - 34000); B = bases(F); Xd = design(B); out = np.zeros(T.shape)
        for s in range(st, n, 744 * 3):
            b = fit(Xd, T, slice(1500, s - 130)); out[s:s + 744 * 3] = pred(b, Xd[s:s + 744 * 3])
        S = ewm(out, span)
        if blend: S = dm(S) / (np.abs(dm(S[st:])).mean() + 1e-12) + blend[0] * blend[1](B) / (np.abs(blend[1](B)).mean() + 1e-12)
        rr, g, _ = pnl(S[st:], X_[st:]); ed[p] = rr.mean() / rr.std()
    return dict(crowd_min=round(amin, 1), nearest=near, v5=round(a5, 1), val=round(r.mean() / r.std(), 4),
                **{f'e{p}': round(v, 4) for p, v in ed.items()}, emean=round(np.mean([ed[p] for p in EDGE_FILES[:3]]), 4))


if __name__ == '__main__':
    print('xgb_uncrowded@600', run(600), flush=True)
    print('xgb_uncrowded@1000', run(1000), flush=True)
