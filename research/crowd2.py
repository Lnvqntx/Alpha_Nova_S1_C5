"""Target-fitted crowd: models a typical competitor would fit (per period, on the training rows, then
predict the validation rows), turned into gauge-fixed val trajectories. Tested against the site's
reported nearest-signal angles for all our uploads. Output: cache/crowd2_traj.pkl + table.

Families
  xgb_raw  : XGBoost on the 6 raw features (demo-style), depths 2/4
  xgb_rank : XGBoost on cross-sectional ranks of the 6 features + simple diffs
  ridge    : ridge on cross-sectional ranks of 15 base transforms
Each prediction is optionally EWM-smoothed (1, 24, 168, 600) as competitors do for turnover.
"""
import sys, os, pickle, numpy as np, pandas as pd, xgboost as xgb
sys.path.insert(0, '.'); sys.path.insert(0, 'research')
from city_tools import compute_gauge_fixed
from h12 import ewm, rk, dm

REP = {'v2': 51.79, 'v3': 62.39, 'v5': 62.11, 'v7': 51.35, 'v8': 25.49, 'v9': 50.70, 'v11': 53.76, 'v12': 50.03}
SPANS = (1, 24, 168, 600)
OUT = 'cache/crowd2_traj.pkl'


def design(F, kind):
    g = [np.nan_to_num(F[i].astype(float)) for i in range(6)]
    f5 = np.sign(g[4]) * np.log1p(np.abs(g[4]))
    if kind == 'raw':
        return np.stack([g[0], g[1], g[2], g[3], f5, g[5]], -1)
    d1 = np.diff(g[0], axis=0, prepend=g[0][:1]); vol = np.sqrt(ewm(d1 * d1, 168)) + 1e-8
    base = [g[0], g[1], g[2], g[3], f5, g[5], g[0] - g[1], g[2] - g[3], g[0] - g[2], g[0] - g[3], g[0] / vol, vol,
            np.abs(f5), ewm(f5, 72), ewm(g[5], 168)]
    if kind == 'rank6':
        base = base[:6] + base[6:10]
    return np.stack([rk(b) for b in base], -1)


def fit_predict(F, T, n_tr, kind, model, stride=4):
    X = design(F, kind); K = X.shape[-1]
    A = X[:n_tr:stride].reshape(-1, K); y = T[:n_tr:stride].reshape(-1)
    ok = np.isfinite(y) & np.isfinite(A).all(1)
    if model.startswith('xgb'):
        depth = int(model[-1])
        p = {'objective': 'reg:squarederror', 'max_depth': depth, 'eta': 0.05, 'subsample': 0.8,
             'colsample_bytree': 0.8, 'min_child_weight': 200, 'verbosity': 0, 'nthread': 4, 'seed': 1}
        b = xgb.train(p, xgb.DMatrix(A[ok], label=y[ok]), num_boost_round=100)
        P = b.predict(xgb.DMatrix(X.reshape(-1, K))).reshape(X.shape[:2])
    else:
        A, y = A[ok], y[ok]
        w = np.linalg.solve(A.T @ A + 1e-2 * len(y) * np.eye(K), A.T @ y)
        P = X @ w
    return dm(P)


def build():
    specs = [('raw', 'xgb2'), ('raw', 'xgb4'), ('rank6', 'xgb2'), ('rank15', 'xgb4'), ('rank15', 'ridge'), ('rank6', 'ridge')]
    T_ = {}
    for p in range(1, 32):
        z = np.load(f'cache/{p:03d}.npz'); F, T = z['F'], z['T']; n = T.shape[0]; nv = min(800, int(.2 * n))
        gm = np.load(f'data/train/gauge/{p:03d}.small.gauge.npy')
        for kind, model in specs:
            P = fit_predict(F, T, n - nv, kind, model)
            for sp in SPANS:
                S = dm(ewm(P, sp)[n - nv:])
                T_.setdefault(f'{model}_{kind}@{sp}', []).append(compute_gauge_fixed(S[:len(gm)], gm[:len(S)]))
        print('period', p, flush=True)
    T_ = {k: np.concatenate(v) for k, v in T_.items()}
    pickle.dump(T_, open(OUT, 'wb'))
    return T_


if __name__ == '__main__':
    T_ = pickle.load(open(OUT, 'rb')) if os.path.exists(OUT) else build()
    for extra in ('demo',):
        T_[extra] = np.load(f'cache/gf_{extra}.npy')
    if os.path.exists('cache/gf_demoeng.npy'):
        T_['demo_engineered'] = np.load('cache/gf_demoeng.npy')
    G = {n: np.load(f'cache/gf_{n}.npy') for n in REP}
    rows = []
    for k, X in T_.items():
        a = {n: float(np.degrees(np.arccos(np.clip((X * G[n]).sum(1).mean(), -1, 1)))) for n in REP}
        viol = sum(max(0, REP[n] - a[n]) for n in REP if n != 'v8')
        tight = [n for n in REP if n != 'v8' and abs(a[n] - REP[n]) < 4]
        rows.append(dict(sig=k, viol=round(viol, 1), tight=','.join(tight), **{n: round(a[n], 1) for n in REP}))
    D = pd.DataFrame(rows).sort_values('viol')
    pd.set_option('display.width', 250); print(D.to_string(index=False))
