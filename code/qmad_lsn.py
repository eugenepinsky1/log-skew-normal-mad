"""Quartile-MAD estimation of LSN(xi, w, a) on the original (gross-return) scale.

E|X - b| = b (2 F_Z(c) - 1) - mu + 2 U(c),  c = (log b - xi)/w,
U(c) = E[X 1{X > b}] = 2 exp(xi + w^2/2) Phi2(w - c, delta w; delta).
The MADs about the model quartiles are exp(xi) * A_j(w, a); dividing by the median
removes xi and leaves three equations in (w, a), solved by least squares.
"""
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.integrate import quad
from scipy.stats import norm
from lsn import sn_cdf, delta_of, lsn_moment

P = np.array([0.25, 0.5, 0.75])


def Phi2_neg(h, k, rho):
    """Accurate standard bivariate normal CDF via a one-dimensional integral."""
    s = np.sqrt(1 - rho * rho)
    return quad(lambda u: norm.pdf(u) * norm.cdf((k - rho * u) / s), -np.inf, h,
                epsabs=1e-14, epsrel=1e-12, limit=200)[0]


def upper_partial(c, xi, w, a):
    d = delta_of(a)
    return 2 * np.exp(xi + 0.5 * w * w) * Phi2_neg(w - c, d * w, d)


def lsn_mad_about(b, xi, w, a):
    """E|X - b| for X ~ LSN(xi, w, a) and any b > 0 (Theorem 2)."""
    c = (np.log(b) - xi) / w
    mu = lsn_moment(1, xi, w, a)
    return b * (2 * sn_cdf(c, a) - 1) - mu + 2 * upper_partial(c, xi, w, a)


def sn_quartiles(a):
    return np.array([brentq(lambda z: sn_cdf(z, a) - p, -15, 15, xtol=1e-13) for p in P])


def B(w, a):
    """MADs about the model quartiles divided by the median, for xi = 0."""
    z = sn_quartiles(a)
    q = np.exp(w * z)
    return np.array([lsn_mad_about(q[j], 0.0, w, a) for j in range(3)]) / q[1]


def sample_b(x):
    q = np.quantile(x, P)
    d = np.abs(x[:, None] - q[None, :]).mean(0)
    return d / q[1], q


def fit_qmad(x, starts=None):
    """Original-scale quartile-MAD estimate (xi, w, a) of LSN from gross returns x > 0."""
    b, q = sample_b(np.asarray(x, float))
    y = np.log(x)
    if starts is None:
        starts = [(y.std(), a0) for a0 in (-3.0, -1.0, 1.0, 3.0)]
    best = None
    for w0, a0 in starts:
        r = least_squares(lambda t: np.log(B(np.exp(t[0]), t[1])) - np.log(b),
                          [np.log(w0), a0], bounds=([-np.inf, -50], [np.inf, 50]),
                          xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if best is None or r.cost < best.cost:
            best = r
    w, a = np.exp(best.x[0]), best.x[1]
    xi = np.log(q[1]) - w * sn_quartiles(a)[1]
    return xi, w, a, best.cost
