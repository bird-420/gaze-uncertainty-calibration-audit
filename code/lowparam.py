"""Low-parameter conditional recalibration on top of an isotonic PIT warp.

Design
------
Baseline:   q_p(x) = mu + sigma * Phi^-1( R(p) ),  R = global isotonic map.
Ours: keep the warp, add a conditional affine correction in calibrated z space

        q_p(x) = mu + sigma * [ c(u) + s(u) * Phi^-1(R(p)) ]
        s(u) = exp(a + b u),   c(u) = c0 + d u,   u = std(log sigma)

4 parameters per angle, ridge-shrunk toward the baseline (a=b=c=d=0 reproduces it exactly).

Why cross-fitting is required
-----------------------------
The calibrated CDF is  F~ = G o F  where G is the empirical CDF of the PIT values
(R = G^-1 is what isotonic fits).  If G is estimated on the same rows that are then
used to fit (a,b,c,d), the isotonic absorbs all the signal and the correction learns
nothing.  So:

    1. split the calibration set into K folds;
    2. for each fold, compute the calibrated PIT (hence z~) on this fold using the PIT
       values of the other folds as the reference ECDF -- out of sample;
    3. fit (a,b,c,d) on the pooled out-of-sample z~ by Gaussian NLL with a ridge;
    4. refit R on all calibration rows for prediction.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression

EPS = 1e-6


def _fit_isotonic(u):
    u = np.sort(np.clip(np.asarray(u, float), EPS, 1 - EPS))
    x = (np.arange(len(u)) + 1) / (len(u) + 1)
    return IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(x, u)


def _ecdf_values(values, reference):
    """Empirical CDF built on `reference`, evaluated at each element of `values`."""
    ref = np.sort(np.asarray(reference, float))
    return np.searchsorted(ref, values, side="right") / (len(ref) + 1.0)


class BasePlusConditional:
    def __init__(self, feature="logsigma", mode="scale_shift", lam=0.5, n_folds=2, cascade=False):
        assert feature in ("logsigma", "sharp")
        assert mode in ("scale", "scale_shift")
        self.feature, self.mode, self.lam, self.n_folds = feature, mode, lam, n_folds
        self.cascade = cascade

    # ---------------------------------------------------------------- helpers
    def _feat(self, df, k):
        if self.feature == "logsigma":
            v = np.log(np.sqrt(np.maximum(df[f"Var_{k}"].to_numpy(float), EPS)))
        else:
            v = np.log(np.minimum(df["Sharp_L"], df["Sharp_R"]).to_numpy(float) + 1e-8)
        return np.asarray(v, float)

    def _feat_std(self, df, k):
        return (self._feat(df, k) - self.mu_feat[k]) / self.sd_feat[k]

    # ------------------------------------------------------------------- fit
    def fit(self, cal):
        cal = cal.reset_index(drop=True)
        n = len(cal)
        self.R0, self.params, self.mu_feat, self.sd_feat, self.R2 = {}, {}, {}, {}, {}
        rng = np.random.default_rng(0)
        order = rng.permutation(n)
        k_folds = int(min(self.n_folds, max(1, n // 20)))
        folds = np.array_split(order, k_folds)

        for k in (1, 2):
            y = cal[f"True_{k}"].to_numpy(float)
            mu = cal[f"Pred_{k}"].to_numpy(float)
            sd = np.sqrt(np.maximum(cal[f"Var_{k}"].to_numpy(float), EPS))
            u_pit = norm.cdf((y - mu) / sd)

            f = self._feat(cal, k)
            self.mu_feat[k] = float(f.mean())
            self.sd_feat[k] = float(f.std() + 1e-9)
            u_feat = (f - self.mu_feat[k]) / self.sd_feat[k]

            # ---- cross-fitted calibrated PIT (out of sample wrt the isotonic)
            z_cf = np.empty(n)
            for fold in folds:
                other = np.setdiff1d(np.arange(n), fold)
                if len(other) < 15:
                    z_cf[fold] = norm.ppf(np.clip(_ecdf_values(u_pit[fold], u_pit), EPS, 1 - EPS))
                else:
                    z_cf[fold] = norm.ppf(np.clip(_ecdf_values(u_pit[fold], u_pit[other]), EPS, 1 - EPS))

            self.params[k] = self._fit_params(z_cf, u_feat)
            self.R0[k] = _fit_isotonic(u_pit)   # final map, all calibration rows

            # optional marginal reset: a second, purely marginal map on the
            # conditionally-adjusted PIT (see the paper for why this is fragile)
            if self.cascade:
                theta = self.params[k]
                a, b = theta[0], theta[1]
                c, d = (theta[2], theta[3]) if len(theta) == 4 else (0.0, 0.0)
                s = np.exp(np.clip(a + b * u_feat, -3, 3))
                z_adj = (c + d * u_feat) + s * z_cf
                self.R2[k] = _fit_isotonic(norm.cdf(np.clip(z_adj, -8, 8)))
        return self

    def _fit_params(self, z, u):
        n_par = 2 if self.mode == "scale" else 4

        def loss(theta):
            a, b = theta[0], theta[1]
            c, d = (theta[2], theta[3]) if n_par == 4 else (0.0, 0.0)
            s = np.exp(np.clip(a + b * u, -3, 3))
            r = (z - (c + d * u)) / s
            return float(np.mean(np.log(s) + 0.5 * r * r) + self.lam * np.sum(np.square(theta)))

        res = minimize(loss, np.zeros(n_par), method="L-BFGS-B", options=dict(maxiter=500, ftol=1e-12))
        return res.x

    # ------------------------------------------------------------- prediction
    def quantiles(self, df, probs, k):
        probs = np.clip(np.asarray(probs, float), EPS, 1 - EPS)
        if self.cascade:
            z_base = norm.ppf(np.clip(self.R2[k].transform(probs), EPS, 1 - EPS))
        else:
            z_base = norm.ppf(np.clip(self.R0[k].transform(probs), EPS, 1 - EPS))
        theta = self.params[k]
        a, b = theta[0], theta[1]
        c, d = (theta[2], theta[3]) if len(theta) == 4 else (0.0, 0.0)
        u = self._feat_std(df, k)
        s = np.exp(np.clip(a + b * u, -3, 3))
        shift = c + d * u
        sd = np.sqrt(np.maximum(df[f"Var_{k}"].to_numpy(float), EPS))
        mu = df[f"Pred_{k}"].to_numpy(float)
        return mu[None, :] + sd[None, :] * (shift[None, :] + s[None, :] * z_base[:, None])
