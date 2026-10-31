"""Slow per-asset characteristics plus a low-capacity timing model (C5 v15).

Part 1 - slow characteristics computed for every asset from the feature history only, turned into
cross-sectional ranks and blended with fixed weights:

  lead/lag      : co-movement of the asset's idiosyncratic 36h move with the market move 36h/72h earlier
                  (and the reverse), and of its low with the average low
  risk structure: frequency of large hourly jumps, loading on the first principal component of
                  idiosyncratic moves, low kurtosis of hourly changes, intrabar range vs close-to-close
                  moves, short beta of 36h moves
  funding       : autocorrelation of funding deviations

The blend is scaled by the inverse of the recent cross-sectional dispersion of hourly changes (risk
targeting, clipped) and smoothed with a short causal EWM.

Part 2 - a shallow gradient-boosted model fit on the training labels whose inputs are same-hour
cross-sectional ranks only (one-hour change of the 36h move, intrabar range, close vs high, close
vs low, flow; no rolling windows). Its output is smoothed causally and the static per-asset tilt is
removed by subtracting a slow causal mean of its own past output.

The two parts are standardised on the training slice and added; the result is de-meaned.

Everything is causal (rows <= t only). Every exponentially weighted mean is truncated to 3x its
span, and predict() prepends up to 20,000 rows of genuinely earlier history, so the forecast for an
hour does not depend on where that hour sits in the frame.
"""

import warnings

import numpy as np
import pandas as pd

from predictor import Predictor

warnings.filterwarnings("ignore")


class BalancedBlendPredictor(Predictor):

    def __init__(self):
        self.span = 24
        self.disp_span = 168
        self.scale_clip = 3.0
        self.max_hist = 20000
        self.fit_stride = 4
        self.lam = 0.0
        self.weights = {'T2': 0.046, 'X2': 0.177, 'K': 0.105, 'lev': 0.058, 'vol168': 0.068, 'upbeta': 0.029, 'lev168': 0.202, 'fundac168': 0.271, 'rngmkt720': 0.041}
        self.ov_names = ["jump", "jump168", "fundvol", "fundvol168", "flowvol", "flowvol168",
                         "rngmkt", "rngmkt720", "fundsign720", "lev168"]
        self.xgb_params = {"objective": "reg:squarederror", "max_depth": 3, "eta": 0.05,
                           "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 2000,
                           "reg_lambda": 20.0, "verbosity": 0, "nthread": 2, "seed": 11}
        self.n_rounds = 60
        self.booster = None
        self.ov_scale = 0.0
        self.scale_ref = 1.0
        self.history = None
        # timing model: low-capacity XGB on same-hour cross-sectional ranks (no rolling windows),
        # smoothed, with the static per-asset tilt removed causally (slow mean of its own past output)
        self.c_t = 1.5
        self.core_w = 1.0
        self.core_detilt = 0
        self.t_span = 600
        self.t_detilt = 2000
        self.proj_t = True
        self.t_set = "persist_nf"
        self.proj_smooth = True
        self.t_params = {"objective": "reg:squarederror", "max_depth": 2, "eta": 0.05,
                         "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 500,
                         "reg_lambda": 5.0, "verbosity": 0, "nthread": 2, "seed": 3}
        self.t_rounds = 30
        self.t_booster = None
        self.core_sd = 1.0
        self.t_sd = 1.0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _rank(a):
        """Cross-sectional rank in [-1, 1]. Values are first quantised (9 significant digits relative to
        the row's largest magnitude) so that floating-point noise can never reorder near-ties."""
        n = a.shape[1]
        a = np.where(np.isfinite(a), a, 0.0)
        sc = np.abs(a).max(axis=1, keepdims=True)
        sc = np.where(sc > 0, sc, 1.0)
        a = np.round(a / sc, 9)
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

    def _comps(self, features, need):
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
        dm = lambda x: x - x.mean(axis=1, keepdims=True)

        def nc(a, b, W):
            return e(a * b, W) / np.sqrt((e(a * a, W) + eps) * (e(b * b, W) + eps))

        def avg_rank(parts):
            return rk(sum(rk(x) for x in parts) / len(parts))

        def s36(x, k):
            return sum(L(x, 36 * j) for j in range(k))

        def lev(W):
            lv = np.log(vol)
            return nc(r, lv - L(lv, 36), W)

        def park(W):
            return -e(rng ** 2, W) / (e(r ** 2, W) + eps)

        def fundvol(W):
            return np.sqrt(e((fund - e(fund, W)) ** 2, W))

        def fundac(W):
            x = dm(fund) - e(dm(fund), 2000)
            return nc(x, L(x, 24), W)

        def flowvol(W):
            return np.sqrt(e((f5 - e(f5, W)) ** 2, W))

        def flowshare(W):
            af = np.abs(f5)
            return e(af, W) / (e(af.mean(axis=1, keepdims=True), W) + eps)

        def jump(W):
            # continuous count of large moves: 0 below 2.5 vol, 1 above 3.5 vol, linear in between
            return e(np.clip(np.abs(d1) / vol - 2.5, 0.0, 1.0), W)

        def volratio(W):
            return np.sqrt(e(d1 * d1, W // 4) / (e(d1 * d1, 4 * W) + eps))

        def rngmkt(W):
            rm = rng.mean(axis=1, keepdims=True)
            return nc(dm(rng), rm - e(rm, 2000), W)

        def hilocorr(W):
            return nc(dm(hi), dm(lo), W)

        def pc1(W, sp):
            cov = e(ri[:, :, None] * ri[:, None, :], W)
            _, V = np.linalg.eigh(cov)
            return e(np.abs(V[:, :, -1]), sp)

        def beta36(W):
            return e(ri * m, W) / (e(m * m, W) + eps)

        defs = {
            "T2": lambda: avg_rank([e(sg(r) * sg(L(r, 36)), 720), e(sg(lo) * sg(L(lo, 36)), 720),
                                    e(sg(hi) * sg(L(hi, 36)), 720), e(sg(r) * sg(L(r, 36)), 336),
                                    e(r * L(r, 36), 336),
                                    e(sg(hi) * sg(L(lo, 36)) + sg(lo) * sg(L(hi, 36)), 720),
                                    e(sg(r) * sg(L(r + L(r, 36), 36)), 720)]),
            "X2": lambda: (lambda v720, mm720, v336, mm336, ml: avg_rank([
                e(L(ri, 36) * m, 720) / np.sqrt(v720 * mm720),
                e(ri * L(m, 36), 336) / np.sqrt(v336 * mm336),
                e(sg(ri) * sg(L(m, 36)), 720),
                e(L(ri, 72) * m, 720) / np.sqrt(v720 * mm720),
                e(sg(L(ri, 36)) * sg(m), 720),
                nc(lo - ml, L(ml, 36), 336)]))(e(r * r, 720) + eps, e(m * m, 720) + eps, e(r * r, 336) + eps,
                                                e(m * m, 336) + eps, lo.mean(axis=1, keepdims=True)),
            "B": lambda: avg_rank([beta36(168), beta36(72),
                                   (lambda r72: (lambda m72: e((r72 - m72) * m72, 168) / (e(m72 * m72, 168) + eps))(
                                       r72.mean(axis=1, keepdims=True)))(r + L(r, 36)),
                                   (lambda mh: e((hi - mh) * mh, 168) / (e(mh * mh, 168) + eps))(
                                       hi.mean(axis=1, keepdims=True))]),
            "M": lambda: rk(s36(r, 14)),
            "K": lambda: -rk(e(d1 ** 4, 2000) / (e(d1 * d1, 2000) ** 2 + eps)),
            "lev": lambda: rk(lev(720)), "lev168": lambda: rk(lev(168)),
            "npark": lambda: rk(park(720)), "npark168": lambda: rk(park(168)),
            "fundvol": lambda: rk(fundvol(720)), "fundvol168": lambda: rk(fundvol(168)),
            "fundac": lambda: rk(fundac(720)), "fundac168": lambda: rk(fundac(168)),
            "flowvol": lambda: rk(flowvol(720)), "flowvol168": lambda: rk(flowvol(168)),
            "flowshare": lambda: rk(flowshare(720)), "flowshare168": lambda: rk(flowshare(168)),
            "jump": lambda: rk(jump(720)), "jump168": lambda: rk(jump(168)),
            "volratio": lambda: rk(volratio(720)), "volratio168": lambda: rk(volratio(168)),
            "rngmkt": lambda: rk(rngmkt(168)), "rngmkt720": lambda: rk(rngmkt(720)),
            "hilocorr": lambda: rk(hilocorr(720)), "hilocorr168": lambda: rk(hilocorr(168)),
            "pcbeta1": lambda: rk(pc1(720, 168)), "pc1_720": lambda: rk(pc1(720, 720)),
            "negfund": lambda: rk(-fund),
            "fundsign720": lambda: rk(-e(sg(fund), 720)),
            "lo336": lambda: rk(e(lo / vol, 336)),
            "hi1000": lambda: rk(e(hi / vol, 1000)),
            "mom3": lambda: rk(s36(r, 3)),
            "momv30": lambda: rk(s36(r, 30)),
            "vol168": lambda: rk(np.sqrt(e(d1 * d1, 168))),
            "skew36": lambda: rk(e(r ** 3, 720) / (e(r * r, 720) ** 1.5 + eps)),
            "maxret": lambda: rk(e(np.maximum(r, 0.0) ** 2, 720) / (e(r * r, 720) + eps)),
            "corrmkt168": lambda: (lambda md: rk(e(dm(d1) * md, 168) / np.sqrt(e(dm(d1) ** 2, 168) * e(md * md, 168) + eps)))(
                d1.mean(axis=1, keepdims=True)),
            "upbeta": lambda: (lambda mp: rk(e(ri * mp, 168) / (e(mp * mp, 168) + eps)))(np.maximum(m, 0.0)),
            "betaasym": lambda: (lambda mp, mn: rk(e(ri * mp, 336) / (e(mp * mp, 336) + eps)
                                                   - e(ri * mn, 336) / (e(mn * mn, 336) + eps)))(
                np.maximum(m, 0.0), np.minimum(m, 0.0)),
        }
        C = {k: defs[k]() for k in need}
        return C, cols, d1

    def _need(self):
        return sorted(set(k for k, w in self.weights.items() if w > 0) | set(self.ov_names))

    def _scale(self, d):
        dd = d - d.mean(axis=1, keepdims=True)
        disp = np.sqrt(self._ewm((dd ** 2).mean(axis=1, keepdims=True), self.disp_span)) + 1e-9
        return np.clip((1.0 / disp) / self.scale_ref, 1.0 / self.scale_clip, self.scale_clip)

    def _core(self, C):
        return sum(w * C[k] for k, w in self.weights.items() if w > 0)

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

    def _tX(self, features):
        cols = features["Feature.1"].columns
        g = {i: np.nan_to_num(features[f"Feature.{i}"][cols].values.astype(float)) for i in range(1, 7)}
        rk = self._rank
        base = [rk(g[6]), rk(g[1])]
        if self.t_set == "persist_nf":
            X = [rk(g[1]), rk(g[3]), rk(g[4]), rk(np.abs(g[1])), rk(g[3] + g[4])]
        elif self.t_set == "persist":
            fd = g[6] - np.median(g[6], axis=1, keepdims=True)
            X = [rk(g[6]), rk(g[1]), rk(g[3]), rk(g[4]), rk(np.abs(g[1])), rk(np.abs(fd))]
        elif self.t_set == "alt2":
            X = [rk(g[3] - g[4]), rk(g[5]), rk(g[1] - g[4]), rk(np.abs(g[1] - g[2]))]
        elif self.t_set == "alt":
            X = [rk(g[1] - g[2]), rk(g[3] - g[4]), rk(g[1] - g[3]), rk(g[5]), rk(g[1] - g[4])]
        elif self.t_set == "nofund":
            X = [rk(g[1]), rk(g[1] - g[2]), rk(g[3] - g[4]), rk(g[1] - g[3]), rk(g[5])]
        else:
            X = [rk(g[6]), rk(g[1]), rk(g[1] - g[2]), rk(g[3] - g[4]), rk(g[1] - g[3]), rk(g[5])]
        return np.stack(base + X, axis=-1)

    def _timing(self, features):
        import xgboost as xgb
        X = self._tX(features)
        T, N, K = X.shape
        t = self.t_booster.predict(xgb.DMatrix(X[..., 2:].reshape(-1, K - 2))).reshape(T, N)
        t = self._ewm(t, self.t_span)
        if self.t_detilt > 1:
            t = t - self._lag(self._ewm(t, self.t_detilt), 1)
        t = t - t.mean(axis=1, keepdims=True)
        if self.proj_t:
            Bm = np.stack([X[..., 0], X[..., 1]], axis=-1) if self.proj_t != "fund" else X[..., :1]
            if self.proj_smooth:
                Bm = self._ewm(Bm, self.t_span)
            Bm = Bm - Bm.mean(axis=1, keepdims=True)
            BtB = np.einsum("tnk,tnl->tkl", Bm, Bm) + 1e-9 * np.eye(Bm.shape[-1])
            beta = np.linalg.solve(BtB, np.einsum("tnk,tn->tk", Bm, t)[..., None])[..., 0]
            t = t - np.einsum("tnk,tk->tn", Bm, beta)
        return t

    def _core_signal(self, C, d):
        core = self._core(C)
        if self.booster is not None and self.lam > 0:
            core = core + self.lam * self.ov_scale * self._overlay(C, core)
        out = self._ewm(core * self._scale(d), self.span)
        if self.core_detilt > 1:
            out = out - self._lag(self._ewm(out, self.core_detilt), 1)
        return out

    # ------------------------------------------------------------------ API
    def generate_features(self, features: pd.DataFrame) -> None:
        self.history = features.copy()

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        import xgboost as xgb
        C, cols, d = self._comps(features, self._need())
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
        sc_ = self._core_signal(C, d)
        sc_ = sc_ - sc_.mean(axis=1, keepdims=True)
        v = float(np.std(sc_[len(sc_) // 10:]))
        self.core_sd = v if np.isfinite(v) and v > 1e-12 else 1.0
        self.t_booster = None
        if self.c_t > 0:
            X = self._tX(features)
            it = np.arange(0, len(y), 2)
            A = X[it][..., 2:].reshape(-1, X.shape[-1] - 2)
            yt = y[it].reshape(-1)
            ok = np.isfinite(yt) & np.isfinite(A).all(axis=1)
            if ok.sum() > 5000:
                self.t_booster = xgb.train(self.t_params, xgb.DMatrix(A[ok], label=yt[ok]),
                                           num_boost_round=self.t_rounds)
                t = self._timing(features)
                v = float(np.std(t[len(t) // 10:]))
                self.t_sd = v if np.isfinite(v) and v > 1e-12 else 1.0

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        full, n_hist = self._with_history(features)
        C, cols, d = self._comps(full, self._need())
        s = self.core_w * self._core_signal(C, d) / self.core_sd
        if self.t_booster is not None and self.c_t > 0:
            s = s + self.c_t * self._timing(full) / self.t_sd
        s = s[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)
