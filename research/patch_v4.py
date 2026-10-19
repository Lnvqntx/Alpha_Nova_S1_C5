p='submissions/idio_reversal_v4.py'; s=open(p).read()
old_ov=s[s.index("    def _overlay(self, features):"):s.index("    def _orth(self, s, P):")]
s=s.replace(old_ov,'''    def _overlay(self, features):
        """Linear overlay on contemporaneous ranks, fixed scale from train(). Linear, so
        EWM(overlay) == overlay(EWM features) -- which is what train() fits."""
        if self.beta is None:
            return 0.0
        L = self._overlay_X(features) @ self.beta
        return (L - L.mean(axis=1, keepdims=True)) * self.ov_scale

''')
old_tr=s[s.index("        # (1) learned overlay on the WHOLE batch"):s.index("        # (2) blend weights")]
s=s.replace(old_tr,'''        # (1) learned overlay on the WHOLE batch: ridge of the target on the EWM-smoothed
        #     contemporaneous ranks (the output is smoothed with the same EWM, so this is
        #     the fit the final predictions actually carry)
        cols0 = list(features["Feature.1"].columns)
        Xr = self._overlay_X(features)
        Xs = np.stack([self._ewm(Xr[..., j], self.span) for j in range(Xr.shape[-1])], axis=-1)
        Xo = Xs.reshape(-1, Xs.shape[-1])
        yo = target[cols0].values.reshape(-1)
        good = np.isfinite(yo) & np.isfinite(Xo).all(axis=1)
        self.beta = None
        if good.sum() > 100:
            Xg, yg = Xo[good], yo[good]
            beta = np.linalg.solve(Xg.T @ Xg + self.ridge * len(yg) * 1e-3 * np.eye(Xg.shape[1]), Xg.T @ yg)
            L = Xr.reshape(-1, Xr.shape[-1]) @ beta
            sd = float(np.std(L))
            if np.isfinite(sd) and sd > 1e-12:
                self.beta, self.ov_scale = beta, 0.5 / sd
''')
s=s.replace("        self.beta = None        # overlay coefficients, fit on the whole training batch","        self.beta = None        # overlay coefficients, fit on the whole training batch\n        self.ov_scale = 1.0")
open(p,'w').write(s)
