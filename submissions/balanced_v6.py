"""Balanced blend of slow per-asset characteristics with a learned overlay (C5 v4f).

A set of slow characteristics is computed for every asset from the feature history only and turned
into cross-sectional ranks:

  price-path structure : persistence of consecutive 36h moves, short beta of 36h moves, up-market
                         beta, slow momentum, short-window volatility, co-movement with the average
  risk structure       : jump frequency, leverage effect (moves vs changes in volatility), intrabar
                         range relative to close-to-close moves, co-movement of the asset's range
                         with the average range
  funding / flow       : funding volatility, sign of funding, flow volatility, the asset's share
                         of total flow

The ranks are blended with fixed weights chosen so that no single characteristic, and no simple
pair of them, dominates the forecast. The blend is scaled by the inverse of the recent
cross-sectional dispersion of hourly changes (risk targeting, clipped); a heavily regularised additive
overlay (boosted depth-1 stumps with very large leaves, fit on the training labels; inputs: risk-structure
and funding/flow ranks; output orthogonalised to the blend at every hour) is added; the result is smoothed with a short causal EWM and de-meaned.

Everything is causal (rows <= t only). Every exponentially weighted mean is truncated to 3x its
span (chained look-backs stay under one year), and predict() prepends up to 20,000 rows of genuinely
earlier history, so the forecast for an hour does not depend on where that hour sits in the frame.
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
        self.lam = 1.0
        self.weights = {"T2": 0.169, "B": 0.043, "M": 0.089, "fundvol": 0.088, "jump": 0.019,
                        "vol168": 0.018, "corrmkt168": 0.012, "upbeta": 0.010, "rngmkt": 0.026,
                        "flowvol": 0.029, "lev168": 0.012, "npark168": 0.011, "fundvol168": 0.092,
                        "flowvol168": 0.095, "flowshare168": 0.005, "jump168": 0.175,
                        "rngmkt720": 0.025, "fundsign720": 0.079}
        self.ov_names = ["jump", "jump168", "fundvol", "fundvol168", "flowvol", "flowvol168",
                         "rngmkt", "rngmkt720", "fundsign720", "lev168"]
        self.xgb_params = {"objective": "reg:squarederror", "max_depth": 1, "eta": 0.05,
                           "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 50000,
                           "reg_lambda": 200.0, "verbosity": 0, "nthread": 2, "seed": 11}
        self.n_rounds = 100
        # second, fast overlay: contemporaneous ranks of the raw features (low capacity)
        self.lam_fast = 1.5
        self.detilt_span = 1200
        self.xgb_fast = {"objective": "reg:squarederror", "max_depth": 4, "eta": 0.05,
                         "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 200,
                         "reg_lambda": 5.0, "verbosity": 0, "nthread": 2, "seed": 7}
        self.n_rounds_fast = 100
        self.ovf_span = 1
        self.proj_raw = True
        self.fast_set = "A"
        self.ctx_names = ["jump168", "fundvol168", "flowvol168", "rngmkt", "fundsign720"]
        self.proj_absr = False
        self.core_detilt = 0
        self.fast_after = False
        self.fast_span = 1
        self.booster_fast = None
        self.ovf_scale = 0.0
        self.booster = None
        self.ov_scale = 0.0
        self.scale_ref = 1.0
        self.history = None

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
        c = sum(w * C[k] for k, w in self.weights.items() if w > 0)
        if self.core_detilt > 1:
            c = c - self._ewm(c, self.core_detilt)
        return c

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

    def _fast_X(self, features):
        cols = features["Feature.1"].columns
        g = {i: np.nan_to_num(features[f"Feature.{i}"][cols].values.astype(float)) for i in range(1, 7)}
        rk = self._rank
        fd = g[6] - np.median(g[6], axis=1, keepdims=True)
        # columns 0,1 = plain 36h move / funding level (projected out, never inputs); 2 = |36h move|
        base = [rk(g[1]), rk(g[6]), rk(np.abs(g[1]))]
        X = [rk(np.abs(fd)), rk(np.abs(g[1]))]
        if self.fast_set == "B":
            C, _, _ = self._comps(features, self.ctx_names)
            X += [C[k] for k in self.ctx_names]
        return np.stack(base + X, axis=-1)

    def _overlay_fast(self, Xf, core):
        import xgboost as xgb
        T, N, K = Xf.shape
        ov = self.booster_fast.predict(xgb.DMatrix(Xf[..., 3:].reshape(-1, K - 3))).reshape(T, N)
        ov = ov - ov.mean(axis=1, keepdims=True)
        ov = ov - self._ewm(ov, self.detilt_span)
        # remove, at every hour, the plain funding-level and plain 36h-move directions and the blend itself
        cc = core - core.mean(axis=1, keepdims=True)
        Bm = np.stack([Xf[..., 0], Xf[..., 1]] + ([Xf[..., 2]] if self.proj_absr else []) + [cc], axis=-1) if self.proj_raw else cc[..., None]
        Bm = Bm - Bm.mean(axis=1, keepdims=True)
        BtB = np.einsum("tnk,tnl->tkl", Bm, Bm) + 1e-9 * np.eye(Bm.shape[-1])
        beta = np.linalg.solve(BtB, np.einsum("tnk,tn->tk", Bm, ov)[..., None])[..., 0]
        ov = ov - np.einsum("tnk,tk->tn", Bm, beta)
        return self._ewm(ov, self.ovf_span) if self.ovf_span > 1 else ov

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
        # fast overlay
        Xf = self._fast_X(features)
        Af = Xf[idx][..., 3:].reshape(-1, Xf.shape[-1] - 3)
        gf = np.isfinite(yv) & np.isfinite(Af).all(axis=1)
        self.booster_fast = None
        self.ovf_scale = 0.0
        if self.lam_fast > 0 and gf.sum() > 5000:
            self.booster_fast = xgb.train(self.xgb_fast, xgb.DMatrix(Af[gf], label=yv[gf]),
                                          num_boost_round=self.n_rounds_fast)
            core = self._core(C)
            of = self._overlay_fast(Xf, core)
            sc, so = float(np.std(core)), float(np.std(of))
            self.ovf_scale = sc / so if np.isfinite(so) and so > 1e-12 else 0.0

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        full, n_hist = self._with_history(features)
        C, cols, d = self._comps(full, self._need())
        core = self._core(C)
        if self.booster is not None and self.lam > 0:
            base = core
            core = core + self.lam * self.ov_scale * self._overlay(C, base)
            if self.booster_fast is not None and self.lam_fast > 0:
                fast = self.lam_fast * self.ovf_scale * self._overlay_fast(self._fast_X(full), base)
                if not self.fast_after:
                    core = core + fast
        sc = self._scale(d)
        s = self._ewm(core * sc, self.span)
        if self.fast_after and self.booster is not None and self.booster_fast is not None and self.lam_fast > 0:
            s = s + self._ewm(fast * sc, self.fast_span)
        s = s[n_hist:]
        s = s - s.mean(axis=1, keepdims=True)
        return pd.DataFrame(s, index=features.index, columns=cols).fillna(0.0)
