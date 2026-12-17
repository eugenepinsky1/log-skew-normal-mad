"""Revision: precision, convergence and sensitivity of the MAD- versus variance-optimal comparison.

* min_mad_dual: the Konno-Yamazaki LP solved through its dual (S + 1 variables, k constraints);
  it returns the same weights as portfolio.min_mad (max difference 6e-17 in our test) about 80 times faster.
* replicate:   R independent replications (optimization and evaluation samples redrawn each time);
  both portfolios are evaluated on the same evaluation sample, and the SD gap is also computed exactly.
* convergence: dependence of the MAD-optimal weights on the number of optimization scenarios.
* diagnostics: variation of r(w) = MAD(w)/SD(w) over the simplex and the constants of Proposition 3.
* calibrations: alternative treatments of the shape shrinkage.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import optimize
from scipy.stats import norm
import portfolio as pf
from fitting import nll_sn


def min_mad_dual(Xs):
    """argmin_w mean|(X - mean X) w| over the simplex, via the dual LP max_u min_i (D'u)_i, |u_s| <= 1/S."""
    S, k = Xs.shape
    D = Xs - Xs.mean(0)
    c = np.zeros(S + 1); c[-1] = -1.0
    A = np.hstack([-D.T, np.ones((k, 1))])
    r = optimize.linprog(c, A_ub=A, b_ub=np.zeros(k), bounds=[(-1 / S, 1 / S)] * S + [(None, None)],
                         method='highs', options=dict(primal_feasibility_tolerance=1e-10,
                                                      dual_feasibility_tolerance=1e-10))
    assert r.status == 0, r.message
    w = np.maximum(-r.ineqlin.marginals, 0)
    return w / w.sum()


def exact_sd(C, w):
    return np.sqrt(w @ C @ w)


def replicate(cal, R, rng, wscale=1.0, S_opt=40_000, S_eval=1_000_000):
    xi, w, al, dd, Ob, _ = cal
    E, C = pf.exact_cov(xi, w, dd, Ob, wscale)
    wv = pf.min_var(C)
    out = []
    for _ in range(R):
        wm = min_mad_dual(pf.simulate(xi, w, dd, Ob, S_opt, rng, wscale))
        Xe = pf.simulate(xi, w, dd, Ob, S_eval, rng, wscale)
        (madv, sdv), (madm, sdm) = pf.risk(Xe, wv), pf.risk(Xe, wm)
        out.append(dict(gap_mad=100 * (madv / madm - 1), gap_sd=100 * (sdm / sdv - 1),
                        gap_sd_exact=100 * (exact_sd(C, wm) / exact_sd(C, wv) - 1),
                        turnover=100 * 0.5 * np.abs(wv - wm).sum(), r_v=madv / sdv, r_m=madm / sdm,
                        port_sd=exact_sd(C, wv)))
    return wv, out


def grad_logr(X, w, C):
    """Gradient of g = log MAD - log SD at w from scenarios X (MAD part) and the exact covariance C."""
    D = X - X.mean(0); p = D @ w
    mad = np.abs(p).mean()
    gm = (np.sign(p)[:, None] * D).mean(0) / mad
    gs = C @ w / (w @ C @ w)
    return gm - gs, mad


def proj_T(v):
    return v - v.mean()


def fit_sn_fixed_alpha(y, a):
    """ML for (xi, w) with the shape held at a."""
    f = lambda p: nll_sn([p[0], p[1], a], y)
    r = optimize.minimize(f, [y.mean(), np.log(y.std())], method='Nelder-Mead',
                          options=dict(xatol=1e-10, fatol=1e-10, maxiter=4000))
    return r.x[0], np.exp(r.x[1]), -r.fun


def calibrate_variant(Y, variant):
    """variant: 'shrink' (as in the paper), 'shrink_refit' (shrunk shapes, xi and w re-fitted by ML),
    'clip' (ML shapes kept, Psi repaired by eigenvalue clipping), 'half' (shapes x 0.5), 'lognormal' (delta = 0).
    Returns cal tuple and a dict of diagnostics."""
    pars = np.array([pf.fit_sn(Y[:, i]) for i in range(Y.shape[1])])
    xi, w, al = pars.T
    d = al / np.sqrt(1 + al ** 2)
    R = np.corrcoef(Y, rowvar=False)
    info = {}
    if variant in ('shrink', 'shrink_refit'):
        xi_, w_, al_, dd, Ob, s = pf.calibrate(Y)
        if variant == 'shrink_refit':
            for i in range(len(xi)):
                xi[i], w[i], _ = fit_sn_fixed_alpha(Y[:, i], al_[i])
        info['shrink'] = s
    else:
        fac = dict(clip=1.0, half=0.5, lognormal=0.0)[variant]
        dd = fac * d
        v = 1 - 2 * dd ** 2 / np.pi
        Ob = R * np.sqrt(np.outer(v, v)) + 2 / np.pi * np.outer(dd, dd)
        np.fill_diagonal(Ob, 1.0)
        Psi = Ob - np.outer(dd, dd)
        lam, U = np.linalg.eigh(Psi)
        if lam.min() < 1e-6:
            Psi = U @ np.diag(np.maximum(lam, 1e-6)) @ U.T
            sc = np.sqrt((1 - dd ** 2) / np.diag(Psi))
            Psi = Psi * np.outer(sc, sc)
            Ob = Psi + np.outer(dd, dd)
        info['shrink'] = fac
    al_used = dd / np.sqrt(1 - dd ** 2)
    # implied correlation of Z
    v = 1 - 2 * dd ** 2 / np.pi
    Rz = (Ob - 2 / np.pi * np.outer(dd, dd)) / np.sqrt(np.outer(v, v))
    info['max_corr_err'] = np.abs(Rz - R)[np.triu_indices(len(R), 1)].max()
    return (xi, w, al_used, dd, Ob, info['shrink']), info
