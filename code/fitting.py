"""Maximum-likelihood fits and likelihood-ratio tests of a = 0 (log-normality)."""
import numpy as np
from scipy import optimize
from scipy.stats import norm, t as tdist


def nll_sn(p, z):
    xi, lw, a = p
    w = np.exp(lw)
    return -np.sum(np.log(2 / w) + norm.logpdf((z - xi) / w) + norm.logcdf(a * (z - xi) / w))


def nll_st(p, z, a_fixed=None):
    if a_fixed is None:
        xi, lw, a, lnu = p
    else:
        (xi, lw, lnu), a = p, a_fixed
    w, nu = np.exp(lw), np.exp(lnu)
    y = (z - xi) / w
    return -np.sum(np.log(2 / w) + tdist.logpdf(y, nu)
                   + tdist.logcdf(a * y * np.sqrt((nu + 1) / (nu + y * y)), nu + 1))


def _best(f, starts, z, bounds, **kw):
    g = (lambda p, z: f(p, z, **kw)) if kw else f
    return min((optimize.minimize(g, s, args=(z,), method='L-BFGS-B', bounds=bounds) for s in starts),
               key=lambda r: r.fun)


def standardize(x):
    return (x - x.mean()) / x.std()


def lr_sn(z):
    """LR statistic for a = 0 in SN fitted to standardized z (normal MLE is (0, 1)).
    Returns (LR, a_hat)."""
    sn = _best(nll_sn, [[0, 0, 0], [0.8, 0.3, -2], [-0.8, 0.3, 2], [0.5, 0.1, -1], [-0.5, 0.1, 1]],
               z, [(-5, 5), (-3, 3), (-30, 30)])
    return max(0.0, 2 * (nll_sn([0, 0, 0], z) - sn.fun)), sn.x[2]


def lr_st(z):
    """LR statistic for a = 0 within the skew-t (symmetric t vs skew-t). Returns (LR, a_hat, nu_hat)."""
    nub = (np.log(2.05), np.log(500))
    t0 = _best(nll_st, [[0, 0, np.log(4)], [0, -0.2, np.log(10)], [0, 0, np.log(30)]], z,
               [(-5, 5), (-3, 3), nub], a_fixed=0.0)
    s = t0.x
    st = _best(nll_st, [[s[0], s[1], 0, s[2]], [0.5, s[1], -1, s[2]], [-0.5, s[1], 1, s[2]],
                        [1, s[1] + .2, -3, s[2]], [-1, s[1] + .2, 3, s[2]]], z,
               [(-5, 5), (-3, 3), (-30, 30), nub])
    return max(0.0, 2 * (t0.fun - st.fun)), st.x[2], np.exp(st.x[3])


def bootstrap_p(stat, n, B, rng):
    """Parametric-bootstrap p-value of lr_sn under normality. The SN information matrix is
    singular at a = 0, so the chi-square(1) reference is checked rather than assumed."""
    sims = np.array([lr_sn(standardize(rng.standard_normal(n)))[0] for _ in range(B)])
    return (1 + np.sum(sims >= stat)) / (B + 1)


def null_lr(n, B, rng):
    """B draws of lr_sn under normality for sample size n (pivotal: does not depend on the data)."""
    return np.array([lr_sn(standardize(rng.standard_normal(n)))[0] for _ in range(B)])
