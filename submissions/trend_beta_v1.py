"""Trend persistence + short beta + slow momentum + low kurtosis + market lead/lag.

Five slow, per-asset characteristics, each measured from the feature history only:

  T  trend persistence   : how often consecutive (non-overlapping) 36h moves of an asset share
                           their sign / co-move, over the trailing ~1-4 weeks (raw, high, low series)
  B  short beta          : co-movement of the asset's 36h moves with the cross-sectional average
                           over the trailing ~3-10 days
  M  slow momentum       : the asset's last 14 x 36h of moves
  K  low kurtosis        : negative tail-heaviness of hourly changes over the trailing ~3 months
  X  market lead / lag   : whether the asset's moves follow, or lead, the cross-sectional average
                           with a 36h delay

Each characteristic is turned into a cross-sectional rank; the five ranks are blended (weights
fit on the training labels with non-negative least squares, shrunk toward equal weights), the
blend is scaled by the inverse of the recent cross-sectional dispersion of hourly changes
(risk targeting, clipped), smoothed with a short causal EWM for turnover, and de-meaned.

Everything is causal: the forecast at hour t uses rows <= t only. predict() prepends genuinely
earlier rows of the history handed over by generate_features() so that every EWM is fully warmed
up (20,000 rows of history >> 10x the longest span), which makes the forecast for a given hour
independent of where that hour sits in the frame.
"""

import warnings

import numpy as np
import pandas as pd

from predictor import Predictor

warnings.filterwarnings("ignore")


class TrendBetaPredictor(Predictor):

    def __init__(self):
        self.span = 24            # final causal smoothing (turnover control)
        self.disp_span = 168      # risk-targeting window
        self.scale_clip = 3.0     # risk scale clipped to [1/3, 3] x its median
        self.shrink = 0.5         # weight on equal weights when blending the five characteristics
        self.fit_stride = 4       # row stride when fitting the blend weights
        self.max_hist = 20000     # rows of earlier history prepended in predict()
        self.names = ["T", "B", "M", "K", "X"]
        self.w = np.ones(5) / 5.0
        self.scale_ref = 1.0
        self.history = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _rank(a):
        n = a.shape[1]
        a = np.where(np.isfinite(a), a, 0.0)
        r = pd.DataFrame(a).rank(axis=1, method="average").values - 1.0
        return (r - (n - 1) / 2.0) / ((n - 1) / 2.0)

    @staticmethod
    def _ewm(a, span, horizon=4):
        """Causal exponentially weighted mean (adjust=True weights) truncated to the last
        horizon*span rows: identical weights inside that window, exactly zero outside, so a
        value never depends on rows more than horizon*span hours before it."""
        from scipy.signal import lfilter
        a = np.asarray(a, dtype=float)
        if span <= 1:
            return a.copy()
        w = 1.0 - 2.0 / (span + 1.0)
        K = int(horizon * span)
        num = lfilter([1.0], [1.0, -w], a, axis=0)
        den = lfilter([1.0], [1.0, -w], np.ones((a.shape[0], 1)), axis=0)
        if K < a.shape[0]:
            wk = w ** K
            num[K:] = num[K:] - wk * num[:-K]
            den[K:] = den[K:] - wk * den[:-K]
        return num / den

    @staticmethod
    def _lag(a, l):
        out = np.zeros_like(a)
        if 0 < l < len(a):
            out[l:] = a[: len(a) - l]
        return out

    def _sum36(self, x, m):
        s = np.zeros_like(x)
        for j in range(m):
            s = s + self._lag(x, 36 * j)
        return s

    def _chars(self, features):
        """(T, N, 5) cross-sectional ranks of the five characteristics."""
        cols = features["Feature.1"].columns
        r = np.nan_to_num(features["Feature.1"][cols].values.astype(float))
        hi = np.nan_to_num(features["Feature.3"][cols].values.astype(float))
        lo = np.nan_to_num(features["Feature.4"][cols].values.astype(float))
        e, L, rk = self._ewm, self._lag, self._rank
        eps = 1e-14
        m = r.mean(axis=1, keepdims=True)
        ri = r - m
        mh = hi.mean(axis=1, keepdims=True)
        # T: trend persistence
        sg = np.sign
        t_parts = [e(sg(r) * sg(L(r, 36)), 720), e(sg(lo) * sg(L(lo, 36)), 720),
                   e(sg(hi) * sg(L(hi, 36)), 720), e(sg(r) * sg(L(r, 36)), 336),
                   e(r * L(r, 36), 336)]
        T = sum(rk(x) for x in t_parts) / len(t_parts)
        # B: short beta of 36h moves
        r72 = r + L(r, 36)
        m72 = r72.mean(axis=1, keepdims=True)
        b_parts = [e(ri * m, 168) / (e(m * m, 168) + eps), e(ri * m, 72) / (e(m * m, 72) + eps),
                   e((r72 - m72) * m72, 168) / (e(m72 * m72, 168) + eps),
                   e((hi - mh) * mh, 168) / (e(mh * mh, 168) + eps)]
        B = sum(rk(x) for x in b_parts) / len(b_parts)
        # M: slow momentum
        M = rk(self._sum36(r, 14))
        # K: low kurtosis of hourly changes
        d = np.diff(r, axis=0, prepend=r[:1])
        m2 = e(d * d, 2000)
        K = -rk(e(d ** 4, 2000) / (m2 ** 2 + eps))
        # X: market lead / lag
        v720 = e(r * r, 720) + eps
        mm720 = e(m * m, 720) + eps
        v336 = e(r * r, 336) + eps
        mm336 = e(m * m, 336) + eps
        X = (rk(e(L(ri, 36) * m, 720) / np.sqrt(v720 * mm720)) +
             rk(e(ri * L(m, 36), 336) / np.sqrt(v336 * mm336))) / 2.0
        Z = np.stack([rk(T), rk(B), M, rk(K), rk(X)], axis=-1)
        return Z, cols, d

    def _scale(self, d):
        dd = d - d.mean(axis=1, keepdims=True)
        disp = np.sqrt(self._ewm((dd ** 2).mean(axis=1, keepdims=True), self.disp_span)) + 1e-9
        s = (1.0 / disp) / self.scale_ref
        return np.clip(s, 1.0 / self.scale_clip, self.scale_clip)

    def _with_history(self, features):
        """Prepend up to max_hist rows of genuinely earlier history (rows strictly before the
        frame's first row), when that first row matches the stored history exactly."""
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
        self.history = features.copy()

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        Z, cols, d = self._chars(features)
        dd = d - d.mean(axis=1, keepdims=True)
        disp = np.sqrt(self._ewm((dd ** 2).mean(axis=1, keepdims=True), self.disp_span)) + 1e-9
        med = float(np.median(1.0 / disp[len(disp) // 10:]))
        self.scale_ref = med if np.isfinite(med) and med > 0 else 1.0
        Zs = np.stack([self._ewm(Z[..., j], self.span) for j in range(Z.shape[-1])], axis=-1)
        y = target[list(cols)].values
        idx = np.arange(min(2500, len(y) // 4), len(y), self.fit_stride)
        A = Zs[idx].reshape(-1, Zs.shape[-1])
        yv = y[idx].reshape(-1)
        good = np.isfinite(yv) & np.isfinite(A).all(axis=1)
        A, yv = A[good], yv[good]
        prior = np.ones(Z.shape[-1]) / Z.shape[-1]
        w = prior
        if len(yv) > 1000:
            sol = self._nnls(A, yv)
            if sol.sum() > 0:
                w = self.shrink * prior + (1.0 - self.shrink) * sol / sol.sum()
        self.w = w

    @staticmethod
    def _nnls(A, y, iters=500):
        """Projected-gradient non-negative least squares (small K)."""
        AtA = A.T @ A
        Aty = A.T @ y
        L = np.linalg.eigvalsh(AtA).max() + 1e-12
        x = np.zeros(A.shape[1])
        for _ in range(iters):
            x = np.maximum(0.0, x - (AtA @ x - Aty) / L)
        return x

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        full, n_hist = self._with_history(features)
        Z, cols, d = self._chars(full)
        raw = (Z @ self.w) * self._scale(d)
        s = self._ewm(raw, self.span)[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)
