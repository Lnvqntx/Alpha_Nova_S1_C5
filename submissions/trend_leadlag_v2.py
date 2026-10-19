"""Trend persistence + market lead/lag core, light beta/momentum/kurtosis, learned overlay (v2).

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


class TrendLeadLagPredictor(Predictor):

    def __init__(self):
        self.span = 24            # final causal smoothing (turnover control)
        self.disp_span = 168      # risk-targeting window
        self.scale_clip = 3.0     # risk scale clipped to [1/3, 3] x its median
        self.shrink = 0.5         # weight on equal weights when blending the five characteristics
        self.fit_stride = 4       # row stride when fitting the blend weights
        self.max_hist = 20000     # rows of earlier history prepended in predict()
        self.names = ["T", "X", "B", "M", "K"]
        self.prior = np.array([1.0, 1.0, 0.3, 0.3, 0.3])
        self.w = self.prior / self.prior.sum()
        self.lam = 0.4            # weight of the learned overlay (orthogonalised to the core)
        self.xgb_params = {"objective": "reg:squarederror", "max_depth": 3, "eta": 0.05,
                           "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 2000,
                           "reg_lambda": 20.0, "verbosity": 0, "nthread": 2, "seed": 11}
        self.n_rounds = 60
        self.booster = None
        self.ov_scale = 0.0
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
        # T: trend persistence (raw / high / low series, cross high-low, 72h-to-36h)
        sg = np.sign
        r72 = r + L(r, 36)
        t_parts = [e(sg(r) * sg(L(r, 36)), 720), e(sg(lo) * sg(L(lo, 36)), 720),
                   e(sg(hi) * sg(L(hi, 36)), 720), e(sg(r) * sg(L(r, 36)), 336),
                   e(r * L(r, 36), 336),
                   e(sg(hi) * sg(L(lo, 36)) + sg(lo) * sg(L(hi, 36)), 720),
                   e(sg(r) * sg(L(r72, 36)), 720)]
        t_r = [rk(x) for x in t_parts]
        T = sum(t_r) / len(t_r)
        # B: short beta of 36h moves
        m72 = r72.mean(axis=1, keepdims=True)
        b_parts = [e(ri * m, 168) / (e(m * m, 168) + eps), e(ri * m, 72) / (e(m * m, 72) + eps),
                   e((r72 - m72) * m72, 168) / (e(m72 * m72, 168) + eps),
                   e((hi - mh) * mh, 168) / (e(mh * mh, 168) + eps)]
        b_r = [rk(x) for x in b_parts]
        B = sum(b_r) / len(b_r)
        # M: slow momentum
        M = rk(self._sum36(r, 14))
        # K: low kurtosis of hourly changes
        d = np.diff(r, axis=0, prepend=r[:1])
        m2 = e(d * d, 2000)
        K = -rk(e(d ** 4, 2000) / (m2 ** 2 + eps))
        # X: market lead / lag (36h and 72h delays, magnitude and sign versions)
        ml = lo.mean(axis=1, keepdims=True)
        def nc(a, b, W):
            return e(a * b, W) / np.sqrt((e(a * a, W) + eps) * (e(b * b, W) + eps))
        x_parts = [nc(L(ri, 36), m, 720), nc(ri, L(m, 36), 336), e(sg(ri) * sg(L(m, 36)), 720),
                   nc(L(ri, 72), m, 720), e(sg(L(ri, 36)) * sg(m), 720), nc(lo - ml, L(ml, 36), 336)]
        x_r = [rk(x) for x in x_parts]
        X = sum(x_r) / len(x_r)
        Z = np.stack([rk(T), rk(X), rk(B), M, rk(K)], axis=-1)
        P = np.stack(t_r + x_r, axis=-1)          # overlay inputs: novel parts only
        return Z, cols, d, P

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
        import xgboost as xgb
        Z, cols, d, P = self._chars(features)
        dd = d - d.mean(axis=1, keepdims=True)
        disp = np.sqrt(self._ewm((dd ** 2).mean(axis=1, keepdims=True), self.disp_span)) + 1e-9
        med = float(np.median(1.0 / disp[len(disp) // 10:]))
        self.scale_ref = med if np.isfinite(med) and med > 0 else 1.0
        y = target[list(cols)].values
        idx = np.arange(min(2500, len(y) // 4), len(y), self.fit_stride)
        # (1) blend weights of the five characteristics: NNLS shrunk toward the prior
        Zs = np.stack([self._ewm(Z[..., j], self.span) for j in range(Z.shape[-1])], axis=-1)
        A = Zs[idx].reshape(-1, Zs.shape[-1])
        yv = y[idx].reshape(-1)
        good = np.isfinite(yv) & np.isfinite(A).all(axis=1)
        prior = self.prior / self.prior.sum()
        w = prior
        if good.sum() > 1000:
            sol = self._nnls(A[good], yv[good])
            if sol.sum() > 0:
                w = self.shrink * prior + (1.0 - self.shrink) * sol / sol.sum()
        self.w = w
        # (2) learned overlay: gradient boosting on the individual characteristic ranks
        K = P.shape[-1]
        Ap = P[idx].reshape(-1, K)
        good = np.isfinite(yv) & np.isfinite(Ap).all(axis=1)
        self.booster = None
        self.ov_scale = 0.0
        if good.sum() > 5000:
            self.booster = xgb.train(self.xgb_params, xgb.DMatrix(Ap[good], label=yv[good]),
                                     num_boost_round=self.n_rounds)
            core = Z @ self.w
            ov = self._overlay(P, core)
            sc, so = float(np.std(core)), float(np.std(ov))
            self.ov_scale = sc / so if np.isfinite(so) and so > 1e-12 else 0.0

    def _overlay(self, P, core):
        """Booster output, de-meaned, with its per-hour projection on the core removed."""
        import xgboost as xgb
        T, N, K = P.shape
        ov = self.booster.predict(xgb.DMatrix(P.reshape(-1, K))).reshape(T, N)
        ov = ov - ov.mean(axis=1, keepdims=True)
        c = core - core.mean(axis=1, keepdims=True)
        num = (ov * c).sum(axis=1, keepdims=True)
        den = (c * c).sum(axis=1, keepdims=True)
        return ov - np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0) * c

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
        Z, cols, d, P = self._chars(full)
        core = Z @ self.w
        if self.booster is not None and self.lam > 0:
            core = core + self.lam * self.ov_scale * self._overlay(P, core)
        raw = core * self._scale(d)
        s = self._ewm(raw, self.span)[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)
