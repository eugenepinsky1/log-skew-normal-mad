"""Fast quartile-MAD (Q-MAD) estimation of the LSN, for bootstrap and simulation.

Same estimator as qmad_lsn.py, but Phi2 uses the Owen-T form (Remark 1, vectorized) and the
skew-normal quartiles are interpolated from a fine table in delta (cubic spline, error < 1e-9).
Also provides the winsorized variant (WQ-MAD), which caps |x - Q_j| at t = k * IQR.
"""
import os
import numpy as np
from scipy import special
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares
from scipy.stats import norm
from lsn import sn_cdf

Phi, T = norm.cdf, special.owens_t
P = np.array([0.25, 0.5, 0.75])
AMAX = 50.0
_TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'sn_quartile_table.npz')


def _build():
    dmax = AMAX / np.sqrt(1 + AMAX ** 2)
    D = np.sin(np.linspace(-np.arcsin(dmax), np.arcsin(dmax), 6001))
    A = D / np.sqrt(1 - D * D)
    Z = np.array([[brentq(lambda z: sn_cdf(z, a) - p, -15, 15, xtol=1e-14) for p in P] for a in A])
    np.savez(_TAB, D=D, Z=Z)


if not os.path.exists(_TAB):
    _build()
_t = np.load(_TAB)
_SPL = [CubicSpline(_t['D'], _t['Z'][:, j]) for j in range(3)]


def zq(a):
    d = a / np.sqrt(1 + a * a)
    return np.array([s(d) for s in _SPL])


def Phi2v(h, k, rho):
    """Vectorized Owen-T form of the bivariate normal CDF (|rho| < 1)."""
    h, k = np.broadcast_arrays(np.asarray(h, float), np.asarray(k, float))
    s = np.sqrt(1 - rho * rho)
    with np.errstate(divide='ignore', invalid='ignore'):
        Th = np.where(h == 0, np.sign(k) / 4, T(h, (k - rho * h) / np.where(h == 0, 1, h * s)))
        Tk = np.where(k == 0, np.sign(h) / 4, T(k, (h - rho * k) / np.where(k == 0, 1, k * s)))
    beta = np.where((h * k > 0) | ((h * k == 0) & (h + k >= 0)), 0.0, 0.5)
    out = 0.5 * (Phi(h) + Phi(k)) - Th - Tk - beta
    both = (h == 0) & (k == 0)
    return np.where(both, 0.25 + np.arcsin(rho) / (2 * np.pi), out)


def M(b, w, a):
    """E|X - b| for X ~ LSN(0, w, a), vectorized in b (b <= 0 allowed)."""
    b = np.asarray(b, float)
    d = a / np.sqrt(1 + a * a)
    mu = 2 * np.exp(w * w / 2) * Phi(d * w)
    bp = np.where(b > 0, b, 1.0)
    c = np.log(bp) / w
    val = bp * (2 * (Phi(c) - 2 * T(c, a)) - 1) - mu + 4 * np.exp(w * w / 2) * Phi2v(w - c, d * w, d)
    return np.where(b > 0, val, mu - b)


def Bfun(w, a, k=None):
    """Scale-free MADs about the model quartiles / median; winsorized at k*IQR if k is given."""
    z = zq(a); q = np.exp(w * z)
    if k is None:
        return M(q, w, a) / q[1]
    t = k * (q[2] - q[0])
    return (t + M(q, w, a) - 0.5 * (M(q + t, w, a) + M(q - t, w, a))) / q[1]


def sample_b(x, k=None):
    q = np.quantile(x, P)
    dev = np.abs(x[:, None] - q[None, :])
    if k is not None:
        dev = np.minimum(dev, k * (q[2] - q[0]))
    return dev.mean(0) / q[1], q


def fit(x, k=None, starts=(-3.0, -1.0, 1.0, 3.0)):
    """Q-MAD (k=None) or WQ-MAD estimate (xi, w, a) from gross returns x > 0."""
    x = np.asarray(x, float)
    b, q = sample_b(x, k)
    w0 = np.log(x).std(); lb = np.log(b)
    best = None
    for a0 in starts:
        r = least_squares(lambda t: np.log(Bfun(np.exp(t[0]), t[1], k)) - lb, [np.log(w0), a0],
                          bounds=([-np.inf, -AMAX + 1e-6], [np.inf, AMAX - 1e-6]), xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if best is None or r.cost < best.cost:
            best = r
    w, a = np.exp(best.x[0]), best.x[1]
    return np.log(q[1]) - w * zq(a)[1], w, a, best.cost
