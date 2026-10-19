"""Diversified slow-characteristic blend with a learned overlay (C5 v3b, balanced weights).

Eighteen slow, per-asset characteristics, each computed from the feature history only and turned
into a cross-sectional rank, are blended with fixed weights chosen so that no single family
dominates the forecast:

  price-path structure : persistence of consecutive 36h moves, lagged co-movement with the
                         cross-sectional average, short beta, up-market beta, up/down beta
                         asymmetry, 3x36h move
  risk structure       : leverage effect (moves vs changes in volatility), intrabar range relative
                         to close-to-close moves, short/long volatility ratio, jump frequency,
                         loading on the first style factor, high/low co-movement, co-movement of
                         the asset's range with the average range
  funding / flow       : funding level, autocorrelation of funding deviations, flow volatility,
                         slow flow level, the asset's share of total flow

The blend is scaled by the inverse of the recent cross-sectional dispersion of hourly changes
(risk targeting, clipped), a gradient-boosted overlay fit on the training labels (inputs: the
funding / flow / risk-structure ranks; output orthogonalised to the blend at every hour) is
added, and the result is smoothed with a short causal EWM and de-meaned.

Everything is causal (rows <= t only). Every exponentially weighted mean is truncated to 3x its
span, and predict() prepends up to 20,000 rows of genuinely earlier history, so the forecast for
an hour does not depend on where that hour sits in the frame.
"""

import warnings

import numpy as np
import pandas as pd

from predictor import Predictor

warnings.filterwarnings("ignore")


class DiversifiedBlendPredictor(Predictor):

    def __init__(self):
        self.span = 24
        self.disp_span = 168
        self.scale_clip = 3.0
        self.max_hist = 20000
        self.fit_stride = 4
        self.lam = 0.4
        self.names = ["T2", "X2", "B", "lev", "npark", "jump", "volratio", "negfund", "mom3",
                      "flowshare", "upbeta", "betaasym", "rngmkt", "pc1", "fundac", "flowvol",
                      "f5slow", "hilocorr"]
        self.weights = np.array([0.041, 0.024, 0.080, 0.082, 0.041, 0.009, 0.039, 0.160, 0.041,
                                 0.024, 0.018, 0.024, 0.007, 0.089, 0.148, 0.051, 0.041, 0.082])
        self.ov_names = ["lev", "flowshare", "rngmkt", "pc1", "fundac", "flowvol",
                         "f5slow", "negfund", "hilocorr", "volratio", "jump"]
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
    def _ewm(a, span, horizon=3):
        """Causal EWM (adjust=True weights) truncated to the last horizon*span rows."""
        from scipy.signal import lfilter
        a = np.asarray(a, dtype=float)
        if span <= 1:
            return a.copy()
        w = 1.0 - 2.0 / (span + 1.0)
        K = int(horizon * span)
        num = lfilter([1.0], [1.0, -w], a, axis=0)
        den = lfilter([1.0], [1.0, -w], np.ones((a.shape[0],) + (1,) * (a.ndim - 1)), axis=0)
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

    def _comps(self, features):
        cols = features["Feature.1"].columns
        g = lambda i: np.nan_to_num(features[f"Feature.{i}"][cols].values.astype(float))
        r, hi, lo, F5, fund = g(1), g(3), g(4), g(5), g(6)
        e, L, rk = self._ewm, self._lag, self._rank
        eps = 1e-14
        sg = np.sign
        f5 = sg(F5) * np.log1p(np.abs(F5))
        d1 = np.diff(r, axis=0, prepend=r[:1])
        vol = np.sqrt(e(d1 * d1, 168)) + 1e-8
        rng = hi - lo
        m = r.mean(axis=1, keepdims=True)
        ri = r - m
        r72 = r + L(r, 36)

        def nc(a, b, W):
            return e(a * b, W) / np.sqrt((e(a * a, W) + eps) * (e(b * b, W) + eps))

        def avg_rank(parts):
            return rk(sum(rk(x) for x in parts) / len(parts))

        C = {}
        C["T2"] = avg_rank([e(sg(r) * sg(L(r, 36)), 720), e(sg(lo) * sg(L(lo, 36)), 720),
                            e(sg(hi) * sg(L(hi, 36)), 720), e(sg(r) * sg(L(r, 36)), 336),
                            e(r * L(r, 36), 336),
                            e(sg(hi) * sg(L(lo, 36)) + sg(lo) * sg(L(hi, 36)), 720),
                            e(sg(r) * sg(L(r72, 36)), 720)])
        v720 = e(r * r, 720) + eps
        mm720 = e(m * m, 720) + eps
        v336 = e(r * r, 336) + eps
        mm336 = e(m * m, 336) + eps
        ml = lo.mean(axis=1, keepdims=True)
        C["X2"] = avg_rank([e(L(ri, 36) * m, 720) / np.sqrt(v720 * mm720),
                            e(ri * L(m, 36), 336) / np.sqrt(v336 * mm336),
                            e(sg(ri) * sg(L(m, 36)), 720),
                            e(L(ri, 72) * m, 720) / np.sqrt(v720 * mm720),
                            e(sg(L(ri, 36)) * sg(m), 720),
                            nc(lo - ml, L(ml, 36), 336)])
        m72 = r72.mean(axis=1, keepdims=True)
        mh = hi.mean(axis=1, keepdims=True)
        C["B"] = avg_rank([e(ri * m, 168) / (e(m * m, 168) + eps), e(ri * m, 72) / (e(m * m, 72) + eps),
                           e((r72 - m72) * m72, 168) / (e(m72 * m72, 168) + eps),
                           e((hi - mh) * mh, 168) / (e(mh * mh, 168) + eps)])
        lv = np.log(vol)
        C["lev"] = rk(nc(r, lv - L(lv, 36), 720))
        C["jump"] = rk(e((np.abs(d1) > 3.0 * vol).astype(float), 720))
        C["volratio"] = rk(np.sqrt(e(d1 * d1, 180) / (e(d1 * d1, 2880) + eps)))
        C["hilocorr"] = rk(nc(hi - hi.mean(axis=1, keepdims=True), lo - lo.mean(axis=1, keepdims=True), 720))
        C["npark"] = rk(-e(rng ** 2, 720) / (e(r ** 2, 720) + eps))
        C["negfund"] = rk(-fund)
        C["mom3"] = rk(r + L(r, 36) + L(r, 72))
        af = np.abs(f5)
        C["flowshare"] = rk(e(af, 720) / (e(af.mean(axis=1, keepdims=True), 720) + eps))
        mp, mn = np.maximum(m, 0.0), np.minimum(m, 0.0)
        C["upbeta"] = rk(e(ri * mp, 168) / (e(mp * mp, 168) + eps))
        C["betaasym"] = rk(e(ri * mp, 336) / (e(mp * mp, 336) + eps) - e(ri * mn, 336) / (e(mn * mn, 336) + eps))
        rm = rng.mean(axis=1, keepdims=True)
        C["rngmkt"] = rk(nc(rng - rm, rm - e(rm, 2000), 168))
        dr = r - m
        cov = e(dr[:, :, None] * dr[:, None, :], 720)
        _, V = np.linalg.eigh(cov)
        C["pc1"] = rk(e(np.abs(V[:, :, -1]), 168))
        df = fund - fund.mean(axis=1, keepdims=True)
        x = df - e(df, 2000)
        C["fundac"] = rk(nc(x, L(x, 24), 720))
        C["flowvol"] = rk(np.sqrt(e((f5 - e(f5, 720)) ** 2, 720)))
        C["f5slow"] = rk(e(f5, 720))
        return C, cols, d1

    def _scale(self, d):
        dd = d - d.mean(axis=1, keepdims=True)
        disp = np.sqrt(self._ewm((dd ** 2).mean(axis=1, keepdims=True), self.disp_span)) + 1e-9
        return np.clip((1.0 / disp) / self.scale_ref, 1.0 / self.scale_clip, self.scale_clip)

    def _core(self, C):
        return sum(w * C[k] for k, w in zip(self.names, self.weights))

    def _overlay(self, C, core):
        import xgboost as xgb
        P = np.stack([C[k] for k in self.ov_names], axis=-1)
        T, N, K = P.shape
        ov = self.booster.predict(xgb.DMatrix(P.reshape(-1, K))).reshape(T, N)
        ov = ov - ov.mean(axis=1, keepdims=True)
        c = core - core.mean(axis=1, keepdims=True)
        num = (ov * c).sum(axis=1, keepdims=True)
        den = (c * c).sum(axis=1, keepdims=True)
        return ov - np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0) * c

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
        self.history = features.copy()

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        import xgboost as xgb
        C, cols, d = self._comps(features)
        dd = d - d.mean(axis=1, keepdims=True)
        disp = np.sqrt(self._ewm((dd ** 2).mean(axis=1, keepdims=True), self.disp_span)) + 1e-9
        med = float(np.median(1.0 / disp[len(disp) // 10:]))
        self.scale_ref = med if np.isfinite(med) and med > 0 else 1.0
        y = target[list(cols)].values
        idx = np.arange(min(2500, len(y) // 4), len(y), self.fit_stride)
        P = np.stack([C[k] for k in self.ov_names], axis=-1)
        K = P.shape[-1]
        A = P[idx].reshape(-1, K)
        yv = y[idx].reshape(-1)
        good = np.isfinite(yv) & np.isfinite(A).all(axis=1)
        self.booster = None
        self.ov_scale = 0.0
        if good.sum() > 5000:
            self.booster = xgb.train(self.xgb_params, xgb.DMatrix(A[good], label=yv[good]),
                                     num_boost_round=self.n_rounds)
            core = self._core(C)
            ov = self._overlay(C, core)
            sc, so = float(np.std(core)), float(np.std(ov))
            self.ov_scale = sc / so if np.isfinite(so) and so > 1e-12 else 0.0

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        full, n_hist = self._with_history(features)
        C, cols, d = self._comps(full)
        core = self._core(C)
        if self.booster is not None and self.lam > 0:
            core = core + self.lam * self.ov_scale * self._overlay(C, core)
        s = self._ewm(core * self._scale(d), self.span)[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)
