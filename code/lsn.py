"""Closed forms for the skew-normal (SN) and log-skew-normal (LSN) distributions.

Y = xi + w*Z with Z ~ SN(a) (density 2*phi(z)*Phi(a*z)), and X = exp(Y) ~ LSN(xi, w, a).
delta = a / sqrt(1 + a^2).  a = 0 gives the log-normal.
"""
import numpy as np
from scipy import special
from scipy.stats import norm, multivariate_normal

phi, Phi, T = norm.pdf, norm.cdf, special.owens_t


def delta_of(a):
    return a / np.sqrt(1 + a * a)


def sn_cdf(z, a):
    """CDF of SN(a): Phi(z) - 2 T(z, a)."""
    return Phi(z) - 2 * T(z, a)


def Phi2(h, k, rho):
    """Standard bivariate normal CDF P(U <= h, V <= k) with correlation rho."""
    return multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([h, k])


def lsn_moment(t, xi, w, a):
    """E[X^t] = 2 exp(t xi + t^2 w^2 / 2) Phi(delta t w)  (all t real)."""
    return 2 * np.exp(t * xi + 0.5 * t * t * w * w) * Phi(delta_of(a) * t * w)


def lsn_mean_sd(xi, w, a):
    m1 = lsn_moment(1, xi, w, a)
    m2 = lsn_moment(2, xi, w, a)
    return m1, np.sqrt(m2 - m1 * m1)


def lsn_upper_partial(c, xi, w, a):
    """E[X 1{X > exp(xi + w c)}] = 2 exp(xi + w^2/2) Phi2(w - c, delta w; delta)."""
    d = delta_of(a)
    return 2 * np.exp(xi + 0.5 * w * w) * Phi2(w - c, d * w, d)


def lsn_mad(xi, w, a):
    """Mean absolute deviation about the mean of LSN(xi, w, a)."""
    mu, _ = lsn_mean_sd(xi, w, a)
    c = (np.log(mu) - xi) / w
    return 2 * (lsn_upper_partial(c, xi, w, a) - mu * (1 - sn_cdf(c, a)))


def lsn_ratio(w, a):
    """MAD/SD of LSN; scale-free, so it does not depend on xi."""
    _, sd = lsn_mean_sd(0.0, w, a)
    return lsn_mad(0.0, w, a) / sd


def lognormal_mad(xi, w):
    """Known log-normal MAD: 2 mu (2 Phi(w/2) - 1)."""
    mu = np.exp(xi + 0.5 * w * w)
    return 2 * mu * (2 * Phi(w / 2) - 1)


def lognormal_simple_skew(s):
    """Skewness of exp(Y) - 1 when Y ~ N(., s^2)."""
    return (np.exp(s * s) + 2) * np.sqrt(np.exp(s * s) - 1)


def sn_ratio(a):
    """MAD/SD of SN(a), via the w -> 0 limit used as a cross-check (see band.py)."""
    d = delta_of(a)
    mu = np.sqrt(2 / np.pi) * d
    s = np.sqrt(1 - mu * mu)
    # MAD of SN about its mean, Kundu & Pinsky closed form
    om = np.sqrt(1 - d * d)
    aa = d / om if om > 0 else np.inf
    mad = 2 * mu * (Phi(mu) - Phi(mu / om) - 2 * T(mu, aa)) + 4 * phi(mu) * Phi(aa * mu)
    return mad / s
