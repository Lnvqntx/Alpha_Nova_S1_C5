"""Idiosyncratic reversal, orthogonal to plain reversal, plus a learned overlay.

v5: v3's factor-neutral reversal (fixed prior blend) + a low-capacity gradient-boosted
overlay fit on the whole training history (contemporaneous cross-sectional ranks
only, demo_engineered style), de-tilted causally with a slow EWM of its own output.

v3: same hedged-reversal blend as v2, but at every hour the part of the blend that
is explained by plain (un-hedged) reversal signals is regressed out cross-sectionally
(60% of the fit), so what remains is the factor-neutral component of the move.

Idea: short-horizon reversal is strongest on the part of each asset's move that is
NOT explained by common factors. At every hour we estimate the dominant factor
directions from a trailing window of the cross-section (PCA on the 36h-return
feature), project them out of multi-horizon past returns, and fade the residual.
A small carry-like term on Feature.6 is added. The blend is smoothed causally
(EWM) to keep turnover cost low. Blend weights are fit in train() on the most
recent slice of history (non-negative ridge, shrunk toward equal weights).

Everything is causal: at hour t only rows <= t are used.
"""

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from predictor import Predictor

warnings.filterwarnings("ignore")


class IdioPlusPredictor(Predictor):

    def __init__(self):
        self.win = 720          # trailing rows for the factor covariance
        self.k = 6              # factors projected out
        self.ks = (4, 6, 8)     # ensemble over hedge depth
        self.orth_frac = 0.6    # share of the plain-reversal fit removed each hour
        self.lam = 0.6          # weight of the learned overlay
        self.ov_orth = True     # remove the overlay's per-hour projection on the core signal
        self.detilt_span = 1200 # slow causal EWM removed from the overlay (static tilt)
        self.xgb_params = {"objective": "reg:squarederror", "max_depth": 2, "eta": 0.05,
                           "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 500,
                           "reg_lambda": 5.0, "verbosity": 0, "nthread": 2, "seed": 7}
        self.n_rounds = 30
        # v8 additions: steady full-history sleeves added on top of the v5 signal
        self.a_carry = 0.1      # low funding / beta / volatility sleeve
        self.a_mom = 0.2        # short-term momentum / long-term reversal sleeve
        self.a_rng = 0.0        # range sleeve (crowded: keep small)
        self.booster = None
        self.ov_scale = 1.0
        self.min_rows = 120     # below this, no hedge (not enough history)
        self.span = 96          # EWM smoothing of the final blend (turnover control)
        self.fit_rows = 6000    # recent rows used to fit blend weights
        self.shrink = 1.0       # weight on the prior (1.0 = fixed blend)
        self.names = ["h72", "h108", "h36v", "f6"]
        self.prior = np.array([1.0, 1.0, 0.5, 0.5])
        self.w = self.prior.copy()
        self.history = None       # feature history handed over by generate_features()
        self.max_hist = 1500      # rows of past history prepended in predict()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _rank(a):
        """Cross-sectional rank scaled to [-1, 1]; ties share their average rank,
        so the result does not depend on column order."""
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
        """Sum of m consecutive non-overlapping 36h blocks of Feature.1 (past only)."""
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

    def _hedge1(self, d, B, ok):
        proj = np.einsum("tnk,tn->tk", B, d)
        r = d - np.einsum("tnk,tk->tn", B, proj)
        return np.where(ok[:, None], r, d)

    def _hedge(self, M, V, ok):
        """Average of cross-sectional ranks of the residual after removing the top-k
        factors, over several k (V holds all eigenvectors, ascending)."""
        d = M - M.mean(axis=1, keepdims=True)
        out = 0.0
        for k in self.ks:
            out = out + self._rank(-self._hedge1(d, V[:, :, -k:], ok))
        return out / len(self.ks)

    def _components(self, features):
        cols = features["Feature.1"].columns
        f1 = features["Feature.1"][cols].values.astype(float)
        f6 = features["Feature.6"][cols].values.astype(float)
        f1 = np.nan_to_num(f1)
        B, ok = self._factor_basis(f1)
        d1 = np.diff(f1, axis=0, prepend=f1[:1])
        vol = np.sqrt(self._ewm(d1 * d1, 168))
        vol = np.where(vol > 1e-8, vol, 1e-8)
        plain = np.stack([
            self._rank(-f1),
            self._rank(-self._sum36(f1, 2)),
            self._rank(-self._sum36(f1, 3)),
            self._rank(-self._sum36(f1, 7)),
            self._rank(-f1 / vol),
        ], axis=-1)
        comps = [
            self._hedge(self._sum36(f1, 2), B, ok),
            self._hedge(self._sum36(f1, 3), B, ok),
            self._hedge(f1 / vol, B, ok),
            self._rank(self._ewm(np.nan_to_num(f6), 72)),
        ]
        return np.stack(comps, axis=-1), cols, features.index, plain

    def _with_history(self, features):
        """Prepend up to max_hist rows of genuinely earlier feature history, when the
        incoming frame starts inside the history we were given. Only rows strictly
        before the frame's first row are used, and only if that first row's values
        match the stored row exactly; otherwise the frame is used as is."""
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

    def _steady(self, features):
        """Steady full-history sleeves (all causal cross-sectional ranks)."""
        cols = features["Feature.1"].columns
        g = {i: np.nan_to_num(features[f"Feature.{i}"][cols].values.astype(float)) for i in range(1, 7)}
        f1, f2, f3, f4, f6 = g[1], g[2], g[3], g[4], g[6]
        f5 = np.sign(g[5]) * np.log1p(np.abs(g[5]))
        R, E = self._rank, self._ewm
        d1 = np.diff(f1, axis=0, prepend=f1[:1])
        vol = np.sqrt(E(d1 * d1, 168))
        vol = np.where(vol > 1e-8, vol, 1e-8)
        mkt = f1.mean(axis=1, keepdims=True)
        beta = E((f1 - mkt) * mkt, 720)
        f6m = E(f6, 720)
        f6z = (f6 - f6m) / np.sqrt(E((f6 - f6m) ** 2, 720) + 1e-14)
        carry = -0.5 * R(f6) - 0.75 * R(f6z) + 0.25 * R(beta) + 0.5 * R(vol)
        mom = 0.5 * R(f1 / vol) + 0.5 * R(self._sum36(f1, 2)) - 0.5 * R(self._sum36(f1, 30))
        v720 = E(d1 * d1, 720)
        skew = E(d1 ** 3, 720) / np.power(v720 + 1e-14, 1.5)
        rng = (1.0 * R((f3 - f4) / vol) + 0.5 * R(f2 - f4) - 0.5 * R(f1 - f3) + 0.5 * R(f5) - 0.5 * R(skew))
        return carry, mom, rng

    def _orth(self, s, P):
        """Remove orth_frac of the per-row OLS fit of s on the plain-reversal basis P."""
        s = s - s.mean(axis=1, keepdims=True)
        B = P - P.mean(axis=1, keepdims=True)
        BtB = np.einsum("tnk,tnl->tkl", B, B) + 1e-9 * np.eye(B.shape[-1])
        Bts = np.einsum("tnk,tn->tk", B, s)
        beta = np.linalg.solve(BtB, Bts[..., None])[..., 0]
        return s - self.orth_frac * np.einsum("tnk,tk->tn", B, beta)

    # ------------------------------------------------------------------ API
    def generate_features(self, features: pd.DataFrame) -> None:
        """Called by the pipeline with the full feature frame before training.
        We only keep it so predict() can see the history *preceding* its frame."""
        self.history = features.copy()

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        # (1) learned overlay on the whole training history
        cols0 = list(features["Feature.1"].columns)
        X = self._overlay_X(features)
        K = X.shape[-1]
        Xf = X.reshape(-1, K)
        y = target[cols0].values.reshape(-1)
        good = np.isfinite(y) & np.isfinite(Xf).all(axis=1)
        self.booster = None
        if good.sum() > 1000:
            self.booster = xgb.train(self.xgb_params, xgb.DMatrix(Xf[good], label=y[good]),
                                     num_boost_round=self.n_rounds)
            ov = self._overlay(features)
            sd = float(np.std(ov))
            self.ov_scale = 0.5 / sd if np.isfinite(sd) and sd > 1e-12 else 0.0
        # (2) blend weights of the hedged-reversal components
        tail = self.fit_rows + self.win + 200
        Z, cols, _, _ = self._components(features.iloc[-tail:])
        Z = Z[-self.fit_rows:]
        Zs = np.stack([self._ewm(Z[..., j], self.span) for j in range(Z.shape[-1])], axis=-1)
        y = target[list(cols)].values[-self.fit_rows:]
        A = Zs.reshape(-1, Zs.shape[-1])
        yv = y.reshape(-1)
        good = np.isfinite(yv) & np.isfinite(A).all(axis=1)
        A, yv = A[good], yv[good]
        w = self.prior / self.prior.sum()
        if len(yv) > 100:
            lam = 0.1 * len(yv)
            sol = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ yv)
            sol = np.maximum(sol, 0.0)
            if sol.sum() > 0:
                w = self.shrink * w + (1 - self.shrink) * sol / sol.sum()
        self.w = w

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        full, n_hist = self._with_history(features)
        Z, cols, _, plain = self._components(full)
        core = self._orth(Z @ self.w, plain)
        ov = self._overlay(full)
        if self.ov_orth and not np.isscalar(ov):
            c = core - core.mean(axis=1, keepdims=True)
            num = (ov * c).sum(axis=1, keepdims=True)
            den = (c * c).sum(axis=1, keepdims=True)
            ov = ov - np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0) * c
        raw = core + self.lam * ov
        if self.a_carry or self.a_mom or self.a_rng:
            carry, mom, rng = self._steady(full)
            raw = raw + self.a_carry * carry + self.a_mom * mom + self.a_rng * rng
        s = self._ewm(raw, self.span)[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        out = pd.DataFrame(s, index=features.index, columns=cols)
        return out.fillna(0.0)


if __name__ == "__main__":
    from walkforward import walkforward_backtest
    res = walkforward_backtest(HedgedReversalPredictor, data_dir="data/train", universe="small")
    print(res["sharpe"])
