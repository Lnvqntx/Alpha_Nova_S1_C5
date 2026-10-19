"""Steady carry + factor-neutral reversal, risk-scaled.

Three causal sleeves, each a cross-sectional rank (no look-ahead, no position dependence):
  base : low funding (-Feature.6, smoothed) + long-run volatility + market beta
  hb   : the same base, with the top-4 common factors projected out (PCA of the
         trailing 720h cross-section of Feature.1)
  rev  : factor-neutral reversal of 72h and vol-scaled 36h returns (top-6 factors removed)
The sleeves are blended with weights learned in train() (non-negative least squares on
the target, shrunk toward equal weights), smoothed with an EWM (turnover control) and
scaled by the inverse of recent cross-sectional dispersion so calm and volatile months
carry similar risk. The scale constant is fixed in train(), never taken from the frame.
"""

import warnings

import numpy as np
import pandas as pd

from predictor import Predictor

warnings.filterwarnings("ignore")


class SteadyCarryPredictor(Predictor):

    def __init__(self):
        self.win = 720            # trailing rows for factor covariance
        self.min_rows = 120       # no hedge before this much history
        self.k_base = 4           # factors removed from the carry sleeve
        self.k_rev = 6            # factors removed from the reversal sleeve
        self.span = 336           # EWM smoothing of the blend
        self.scale_span = 720     # EWM span of the dispersion estimate
        self.shrink = 0.7         # weight on the equal-weight prior for sleeve weights
        self.fit_stride = 4       # use every 4th row when fitting (speed)
        self.max_hist = 3000      # rows of earlier history prepended in predict()
        self.prior = np.array([1.0, 1.0, 1.0])
        self.w = self.prior.copy()
        self.scale_ref = None     # median dispersion seen in training
        self.history = None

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

    def _basis(self, f1):
        """Per-row eigenvectors (ascending) of the trailing covariance of demeaned f1."""
        T, N = f1.shape
        d = f1 - f1.mean(axis=1, keepdims=True)
        c1 = np.vstack([np.zeros((1, N)), np.cumsum(d, axis=0)])
        c2 = np.concatenate([np.zeros((1, N, N)), np.cumsum(d[:, :, None] * d[:, None, :], axis=0)])
        idx = np.arange(1, T + 1)
        lo = np.maximum(idx - self.win, 0)
        m = (idx - lo).astype(float)
        s1 = c1[idx] - c1[lo]
        s2 = c2[idx] - c2[lo]
        mu = s1 / m[:, None]
        cov = (s2 - m[:, None, None] * mu[:, :, None] * mu[:, None, :]) / np.maximum(m - 1, 1)[:, None, None]
        _, vec = np.linalg.eigh(cov)
        return vec, m >= self.min_rows

    @staticmethod
    def _hedge(M, V, ok, k):
        d = M - M.mean(axis=1, keepdims=True)
        B = V[:, :, -k:]
        r = d - np.einsum("tnk,tk->tn", B, np.einsum("tnk,tn->tk", B, d))
        return np.where(ok[:, None], r, d)

    def _sleeves(self, features):
        cols = features["Feature.1"].columns
        f1 = np.nan_to_num(features["Feature.1"][cols].values.astype(float))
        f6 = np.nan_to_num(features["Feature.6"][cols].values.astype(float))
        d1 = np.diff(f1, axis=0, prepend=f1[:1])
        vol168 = np.sqrt(self._ewm(d1 * d1, 168))
        vol168 = np.where(vol168 > 1e-8, vol168, 1e-8)
        vol720 = np.sqrt(self._ewm(d1 * d1, 720))
        mkt = f1.mean(axis=1, keepdims=True)
        beta = self._ewm((f1 - mkt) * mkt, 720)
        base = -self._rank(self._ewm(f6, 168)) + 0.5 * self._rank(vol720) + 0.5 * self._rank(beta)
        V, ok = self._basis(f1)
        hb = self._rank(self._hedge(base, V, ok, self.k_base))
        rev = 0.5 * (self._rank(-self._hedge(self._sum36(f1, 2), V, ok, self.k_rev))
                     + self._rank(-self._hedge(f1 / vol168, V, ok, self.k_rev)))
        dd = d1 - d1.mean(axis=1, keepdims=True)
        disp = np.sqrt(self._ewm((dd * dd).mean(axis=1, keepdims=True), self.scale_span))[:, 0]
        return np.stack([base, hb, rev], axis=-1), disp, cols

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
        Z, disp, cols = self._sleeves(features)
        good_disp = disp[np.isfinite(disp) & (disp > 0)]
        self.scale_ref = float(np.median(good_disp)) if len(good_disp) else None
        Zs = np.stack([self._ewm(Z[..., j], self.span) for j in range(Z.shape[-1])], axis=-1)
        y = target[list(cols)].values
        sl = slice(min(self.win, len(y) // 4), None, self.fit_stride)
        A = Zs[sl].reshape(-1, Zs.shape[-1])
        yv = y[sl].reshape(-1)
        good = np.isfinite(yv) & np.isfinite(A).all(axis=1)
        w = self.prior / self.prior.sum()
        if good.sum() > 100:
            A, yv = A[good], yv[good]
            # non-negative least squares by projected gradient (no scipy dependency)
            G = A.T @ A / len(yv)
            b = A.T @ yv / len(yv)
            x = np.full(A.shape[1], 1.0 / A.shape[1])
            step = 1.0 / (np.linalg.eigvalsh(G).max() + 1e-12)
            for _ in range(500):
                x = np.maximum(x - step * (G @ x - b), 0.0)
            if x.sum() > 0:
                w = self.shrink * w + (1 - self.shrink) * x / x.sum()
        self.w = w

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        full, n_hist = self._with_history(features)
        Z, disp, cols = self._sleeves(full)
        s = self._ewm(Z @ self.w, self.span)
        s = s - s.mean(axis=1, keepdims=True)
        if self.scale_ref is not None:
            sc = self.scale_ref / np.where(disp > 1e-12, disp, np.nan)
            sc = np.where(np.isfinite(sc), np.clip(sc, 0.1, 10.0), 1.0)
            s = s * sc[:, None]
        s = s[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)


if __name__ == "__main__":
    from walkforward import walkforward_backtest
    res = walkforward_backtest(SteadyCarryPredictor, data_dir="data/train", universe="small")
    print(res["sharpe"])
