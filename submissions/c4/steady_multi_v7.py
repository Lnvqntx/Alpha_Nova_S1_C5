"""Steady multi-factor cross-sectional signal (full-history robust).

Twelve causal cross-sectional ranks, grouped into three sleeves:
  range    : vol-normalised Feature.3-Feature.4, Feature.2-Feature.4, -(Feature.1-Feature.3),
             signed-log Feature.5, realised skew (negative)
  carry    : low funding (-Feature.6 level, -Feature.6 z-score vs its own 720h history),
             market beta, short-horizon volatility
  momentum : 36h (vol-scaled) and 72h momentum, 1080h reversal
Sleeve weights are fit in train() by non-negative least squares on the EWM-smoothed
sleeves against the target and shrunk toward the prior. The blend is smoothed with an
EWM (span 336h) to keep turnover cost low. Everything uses rows <= t only.
"""

import warnings

import numpy as np
import pandas as pd

from predictor import Predictor

warnings.filterwarnings("ignore")


class SteadyMultiPredictor(Predictor):

    def __init__(self):
        self.span = 336
        self.shrink = 0.7         # weight on the prior sleeve weights
        self.fit_stride = 4
        self.max_hist = 3000
        self.prior = np.array([1.0, 1.0, 1.0])
        self.w = self.prior.copy()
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

    def _sleeves(self, features):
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

        rng = (1.0 * R((f3 - f4) / vol) + 0.5 * R(f2 - f4) - 0.5 * R(f1 - f3)
               + 0.5 * R(f5) - 0.5 * R(skew))
        carry = (-0.5 * R(f6) - 0.75 * R(f6z) + 0.25 * R(beta) + 0.5 * R(vol))
        mom = (0.5 * R(f1 / vol) + 0.5 * R(self._sum36(f1, 2)) - 0.5 * R(self._sum36(f1, 30)))
        return np.stack([rng, carry, mom], axis=-1), cols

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
        s = self._ewm(Z @ self.w, self.span)[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)


if __name__ == "__main__":
    from walkforward import walkforward_backtest
    res = walkforward_backtest(SteadyMultiPredictor, data_dir="data/train", universe="small")
    print(res["sharpe"])
