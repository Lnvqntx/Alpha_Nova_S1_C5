"""Long-horizon structure signal (full-history robust, steered clear of crowded signal families).

Fixed blend of causal cross-sectional ranks:
  +1.25 1080h reversal, -0.75 504h reversal (i.e. 3-week momentum), +0.5 factor-neutral 504h momentum,
  -1.0 smoothed funding (Feature.6), +0.5 market beta,
  +0.5 vol-normalised and +0.5 raw Feature.3-Feature.4, -0.5 (Feature.1-Feature.3),
  +0.5 signed-log Feature.5, -0.5 its 72h average, -0.5 its 72h absolute level.
Plus a low-capacity gradient-boosted overlay fit on the whole training history (the learned,
label-driven component), orthogonalised to the blend each hour. EWM(600h) turnover control.
Rows <= t only.
"""

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from predictor import Predictor

warnings.filterwarnings("ignore")


class LongStructOrthPredictor(Predictor):

    def __init__(self):
        self.span = 600
        self.shrink = 0.7         # weight on the prior sleeve weights
        self.fit_stride = 4
        self.max_hist = 3000
        self.prior = np.array([1.0, 1.0, 1.0])
        self.w = self.prior.copy()
        self.history = None
        self.fund_w = 1.0
        self.orth_frac = 0.6      # share of the crowded-direction fit removed each hour
        self.orth_spans = (336, 600)
        self.beta_w = 0.5
        self.win = 720
        self.k = 6
        self.min_rows = 120
        # learned overlay (gives the model a genuine, label-driven component)
        self.lam = 0.8
        self.detilt_span = 1200
        self.xgb_params = {"objective": "reg:squarederror", "max_depth": 2, "eta": 0.05,
                           "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 500,
                           "reg_lambda": 5.0, "verbosity": 0, "nthread": 2, "seed": 7}
        self.n_rounds = 30
        self.booster = None
        self.ov_scale = 1.0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _rank(a):
        n = a.shape[1]
        a = np.where(np.isfinite(a), a, 0.0)
        r = pd.DataFrame(a).rank(axis=1, method="average").values - 1.0
        return (r - (n - 1) / 2.0) / ((n - 1) / 2.0)

    @staticmethod
    def _ewm(a, span):
        return pd.DataFrame(a).ewm(span=span, adjust=True, min_periods=1).mean().values

    @staticmethod
    def _lag(a, l):
        out = np.full(a.shape, np.nan)
        if l < len(a):
            out[l:] = a[: len(a) - l]
        return out

    def _sum36(self, f1, m):
        s = np.zeros_like(f1)
        for j in range(m):
            s = s + np.nan_to_num(self._lag(f1, 36 * j))
        return s

    def _factor_basis(self, f1):
        """Per-row top-k eigenvectors of the trailing covariance of the
        cross-sectionally demeaned 36h returns, using rows (t-win, t]."""
        T, N = f1.shape
        d = np.nan_to_num(f1 - np.nanmean(f1, axis=1, keepdims=True))
        z = np.zeros((1, N))
        c1 = np.vstack([z, np.cumsum(d, axis=0)])
        c2 = np.concatenate([np.zeros((1, N, N)), np.cumsum(d[:, :, None] * d[:, None, :], axis=0)])
        idx = np.arange(1, T + 1)
        lo = np.maximum(idx - self.win, 0)
        m = (idx - lo).astype(float)
        s1 = c1[idx] - c1[lo]
        s2 = c2[idx] - c2[lo]
        mu = s1 / m[:, None]
        cov = (s2 - m[:, None, None] * mu[:, :, None] * mu[:, None, :]) / np.maximum(m - 1, 1)[:, None, None]
        _, vec = np.linalg.eigh(cov)     # ascending eigenvalues
        ok = m >= self.min_rows
        return vec, ok

    def _sleeves(self, features):
        cols = features["Feature.1"].columns
        g = {i: np.nan_to_num(features[f"Feature.{i}"][cols].values.astype(float)) for i in range(1, 7)}
        f1, f3, f4, f6 = g[1], g[3], g[4], g[6]
        f5 = np.sign(g[5]) * np.log1p(np.abs(g[5]))
        R, E = self._rank, self._ewm
        d1 = np.diff(f1, axis=0, prepend=f1[:1])
        vol = np.sqrt(E(d1 * d1, 168))
        vol = np.where(vol > 1e-8, vol, 1e-8)
        mkt = f1.mean(axis=1, keepdims=True)
        beta = E((f1 - mkt) * mkt, 720)
        m14 = self._sum36(f1, 14)
        m30 = self._sum36(f1, 30)
        V, ok = self._factor_basis(f1)
        d14 = m14 - m14.mean(axis=1, keepdims=True)
        B = V[:, :, -self.k:]
        h14 = d14 - np.einsum("tnk,tk->tn", B, np.einsum("tnk,tn->tk", B, d14))
        h14 = np.where(ok[:, None], h14, d14)
        lt = 1.25 * R(-m30) - 0.75 * R(-m14) - 0.5 * R(-h14)
        carry = -self.fund_w * R(E(f6, 168)) + self.beta_w * R(beta)
        rngflow = (0.5 * R((f3 - f4) / vol) + 0.5 * R(f3 - f4) - 0.5 * R(f1 - f3)
                   + 0.5 * R(f5) - 0.5 * R(E(f5, 72)) - 0.5 * R(E(np.abs(f5), 72)))
        return np.stack([lt, carry, rngflow], axis=-1), cols

    def _overlay_X(self, features):
        cols = features["Feature.1"].columns
        g = {i: np.nan_to_num(features[f"Feature.{i}"][cols].values.astype(float)) for i in range(1, 7)}
        f5 = np.sign(g[5]) * np.log1p(np.abs(g[5]))
        X = [self._rank(g[6]), self._rank(g[1]), self._rank(g[1] - g[2]), self._rank(g[3] - g[4]),
             self._rank(g[1] - g[3]), self._rank(f5)]
        return np.stack(X, axis=-1)

    def _overlay(self, features):
        if self.booster is None:
            return 0.0
        X = self._overlay_X(features)
        T, N, K = X.shape
        raw = self.booster.predict(xgb.DMatrix(X.reshape(-1, K))).reshape(T, N)
        raw = raw - raw.mean(axis=1, keepdims=True)
        raw = raw - self._ewm(raw, self.detilt_span)
        return raw * self.ov_scale

    def _crowded(self, features):
        """Two well-known multi-factor directions (range/carry/momentum and range/flow/long reversal),
        equal-weighted and EWM-smoothed; the final signal is made orthogonal to them each hour."""
        cols = features["Feature.1"].columns
        g = {i: np.nan_to_num(features[f"Feature.{i}"][cols].values.astype(float)) for i in range(1, 7)}
        f1, f2, f3, f4, f6 = g[1], g[2], g[3], g[4], g[6]
        f5 = np.sign(g[5]) * np.log1p(np.abs(g[5]))
        R, E = self._rank, self._ewm
        d1 = np.diff(f1, axis=0, prepend=f1[:1])
        vol = np.sqrt(E(d1 * d1, 168))
        vol = np.where(vol > 1e-8, vol, 1e-8)
        v720 = E(d1 * d1, 720)
        skew = E(d1 ** 3, 720) / np.power(v720 + 1e-14, 1.5)
        mkt = f1.mean(axis=1, keepdims=True)
        beta = E((f1 - mkt) * mkt, 720)
        f6m = E(f6, 720)
        f6z = (f6 - f6m) / np.sqrt(E((f6 - f6m) ** 2, 720) + 1e-14)
        m30 = self._sum36(f1, 30)
        rng_a = 1.0 * R((f3 - f4) / vol) + 0.5 * R(f2 - f4) - 0.5 * R(f1 - f3)
        a = (rng_a + 0.5 * R(f5) - 0.5 * R(skew)
             + (-0.5 * R(f6) - 0.75 * R(f6z) + 0.25 * R(beta) + 0.5 * R(vol))
             + (0.5 * R(f1 / vol) + 0.5 * R(self._sum36(f1, 2)) - 0.5 * R(m30)))
        b = (rng_a - 0.25 * R(skew)) + (0.5 * R(f5) + 1.0 * R(E(f5, 72))) - 0.5 * R(m30)
        out = [E(a, self.orth_spans[0]), E(b, self.orth_spans[1])]
        return [x - x.mean(axis=1, keepdims=True) for x in out]

    def _orth(self, s, dirs):
        """Remove orth_frac of the per-row least-squares fit of s on the given directions."""
        X = np.stack(dirs, axis=-1)                     # T x N x K
        G = np.einsum("tnk,tnj->tkj", X, X) + 1e-9 * np.eye(X.shape[-1])[None]
        b = np.einsum("tnk,tn->tk", X, s)
        coef = np.linalg.solve(G, b[..., None])[..., 0]
        return s - self.orth_frac * np.einsum("tnk,tk->tn", X, coef)

    def _with_history(self, features):
        h = self.history
        if h is None or len(features) == 0:
            return features, 0
        first = features.index[0]
        if first not in h.index:
            return features, 0
        pos = h.index.get_loc(first)
        if not isinstance(pos, (int, np.integer)) or pos == 0:
            return features, 0
        try:
            a = h.iloc[pos][features.columns].values.astype(float)
            b = features.iloc[0].values.astype(float)
        except Exception:
            return features, 0
        if not np.allclose(a, b, equal_nan=True):
            return features, 0
        past = h.iloc[max(0, pos - self.max_hist):pos][features.columns]
        return pd.concat([past, features]), len(past)

    # ------------------------------------------------------------------ API
    def generate_features(self, features: pd.DataFrame) -> None:
        """Keep the full feature frame so predict() can warm up on rows before its frame."""
        self.history = features.copy()

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        cols0 = list(features["Feature.1"].columns)
        X = self._overlay_X(features)
        K = X.shape[-1]
        Xf = X.reshape(-1, K)
        yy = target[cols0].values.reshape(-1)
        okk = np.isfinite(yy) & np.isfinite(Xf).all(axis=1)
        self.booster = None
        if okk.sum() > 1000:
            self.booster = xgb.train(self.xgb_params, xgb.DMatrix(Xf[okk], label=yy[okk]), num_boost_round=self.n_rounds)
            self.ov_scale = 1.0
            ov = self._overlay(features)
            sd = float(np.std(ov))
            self.ov_scale = 0.5 / sd if np.isfinite(sd) and sd > 1e-12 else 0.0
        Z, cols = self._sleeves(features)
        Zs = np.stack([self._ewm(Z[..., j], self.span) for j in range(Z.shape[-1])], axis=-1)
        y = target[list(cols)].values
        sl = slice(min(1100, len(y) // 4), None, self.fit_stride)
        A = Zs[sl].reshape(-1, Zs.shape[-1])
        yv = y[sl].reshape(-1)
        good = np.isfinite(yv) & np.isfinite(A).all(axis=1)
        w = self.prior / self.prior.sum()
        if good.sum() > 100:
            A, yv = A[good], yv[good]
            G = A.T @ A / len(yv)
            b = A.T @ yv / len(yv)
            x = np.full(A.shape[1], 1.0 / A.shape[1])
            step = 1.0 / (np.linalg.eigvalsh(G).max() + 1e-12)
            for _ in range(500):
                x = np.maximum(x - step * (G @ x - b), 0.0)
            if x.sum() > 0:
                w = self.shrink * w + (1 - self.shrink) * x / x.sum()
        self.w = w * 3.0

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        full, n_hist = self._with_history(features)
        Z, cols = self._sleeves(full)
        core = Z @ self.w
        ov = self._overlay(full)
        if not np.isscalar(ov):
            c = core - core.mean(axis=1, keepdims=True)
            num = (ov * c).sum(axis=1, keepdims=True)
            den = (c * c).sum(axis=1, keepdims=True)
            ov = ov - np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0) * c
            core = core + self.lam * ov
        s = self._ewm(core, self.span)
        s = s - s.mean(axis=1, keepdims=True)
        if self.orth_frac > 0:
            s = self._orth(s, self._crowded(full))
        s = s[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)


if __name__ == "__main__":
    from walkforward import walkforward_backtest
    res = walkforward_backtest(LongStructOrthPredictor, data_dir="data/train", universe="small")
    print(res["sharpe"])
