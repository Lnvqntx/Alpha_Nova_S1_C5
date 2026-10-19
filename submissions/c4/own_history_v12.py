"""Own-history funding/beta surprises + long-horizon return structure.

Three causal cross-sectional rank sleeves:
  zf6 : each asset's funding (Feature.6, sign flipped) as a z-score against its OWN trailing
        history (EWM 2000h), ranked across assets - "funding unusually low for this asset".
  zb  : each asset's 720h market beta as a z-score against its own 168h history, ranked.
  lt  : +1.25 1080h reversal, -0.75 504h reversal (3-week momentum), +0.5 factor-neutral
        504h momentum (top-6 PCA factors of the trailing 720h removed).
Sleeve weights are fit in train() by non-negative least squares on the EWM-smoothed sleeves
against the target over the whole training history and shrunk toward the prior (1, 0.5, 0.75).
Optional low-capacity gradient-boosted overlay (lam), orthogonalised to the blend each hour.
EWM(600h) turnover control. Rows <= t only.
"""

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from predictor import Predictor

warnings.filterwarnings("ignore")


class OwnHistoryStructPredictor(Predictor):

    def __init__(self):
        self.span = 600
        self.shrink = 0.7         # weight on the prior sleeve weights
        self.fit_stride = 4
        self.max_hist = 6000
        self.prior = np.array([1.0, 0.5, 0.75])
        self.w = self.prior.copy()
        self.history = None
        self.z_f6 = 2000          # own-history window for the funding z-score
        self.z_b = 168            # own-history window for the beta z-score
        self.win = 720
        self.k = 6
        self.min_rows = 120
        # learned overlay (gives the model a genuine, label-driven component)
        self.lam = 0.0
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

    def _tsz(self, x, span):
        m = self._ewm(x, span)
        return (x - m) / np.sqrt(self._ewm((x - m) ** 2, span) + 1e-14)

    def _sleeves(self, features):
        cols = features["Feature.1"].columns
        g = {i: np.nan_to_num(features[f"Feature.{i}"][cols].values.astype(float)) for i in (1, 6)}
        f1, f6 = g[1], g[6]
        R, E = self._rank, self._ewm
        d1 = np.diff(f1, axis=0, prepend=f1[:1])
        m = d1.mean(axis=1, keepdims=True)
        beta = E((d1 - m) * m, 720)
        zf6 = R(self._tsz(-f6, self.z_f6))
        zb = R(self._tsz(beta, self.z_b))
        m14 = self._sum36(f1, 14)
        m30 = self._sum36(f1, 30)
        V, ok = self._factor_basis(f1)
        d14 = m14 - m14.mean(axis=1, keepdims=True)
        B = V[:, :, -self.k:]
        h14 = d14 - np.einsum("tnk,tk->tn", B, np.einsum("tnk,tn->tk", B, d14))
        h14 = np.where(ok[:, None], h14, d14)
        lt = 0.5 * (1.25 * R(-m30) - 0.75 * R(-m14) - 0.5 * R(-h14))
        return np.stack([zf6, zb, lt], axis=-1), cols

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
        if self.lam > 0 and okk.sum() > 1000:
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
        self.w = w * self.prior.sum()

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
        s = self._ewm(core, self.span)[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)


if __name__ == "__main__":
    from walkforward import walkforward_backtest
    res = walkforward_backtest(OwnHistoryStructPredictor, data_dir="data/train", universe="small")
    print(res["sharpe"])
