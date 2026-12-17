"""Revision: Q-MAD / WQ-MAD in the angle parametrization theta = arctan(alpha) = arcsin(delta).

The law of Z = sin(theta)|U0| + cos(theta) U1 is smooth in theta on the closed interval [-pi/2, pi/2],
whose end points are the reflected and ordinary half-normal limits alpha -> -inf and +inf. Fitting
(log w, theta) therefore needs no artificial bound on |alpha|; a bound |alpha| <= A is the box
|theta| <= arctan(A). The skew-normal quartiles are interpolated in theta from a table that includes
the half-normal limits.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares
from scipy.stats import norm
import qmad_fast as qf
from lsn import sn_cdf

P = qf.P
TH_EDGE = np.pi / 2 - 1e-4            # |alpha| <= tan(TH_EDGE) = 1.0e4 ("unbounded" in practice)
_TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'sn_quartile_table_theta.npz')


def _build():
    TH = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 4001)) * np.pi / 2      # denser near the ends
    Z = np.empty((len(TH), 3))
    for i, th in enumerate(TH):
        if abs(th) >= np.pi / 2 - 1e-12:
            Z[i] = norm.ppf((1 + P) / 2) if th > 0 else norm.ppf(P / 2)
        else:
            a = np.tan(th)
            Z[i] = [brentq(lambda z: sn_cdf(z, a) - p, -15, 15, xtol=1e-14) for p in P]
    np.savez(_TAB, TH=TH, Z=Z)


if not os.path.exists(_TAB):
    _build()
_t = np.load(_TAB)
_SPL = [CubicSpline(_t['TH'], _t['Z'][:, j]) for j in range(3)]


def zq_th(th):
    return np.array([s(th) for s in _SPL])


def M_th(b, w, th):
    """E|X - b| for X ~ LSN(0, w, tan th), vectorized in b."""
    return qf.M(b, w, np.tan(th))


def B_th(w, th, k=None):
    z = zq_th(th); q = np.exp(w * z); a = np.tan(th)
    if k is None:
        return qf.M(q, w, a) / q[1]
    t = k * (q[2] - q[0])
    return (t + qf.M(q, w, a) - 0.5 * (qf.M(q + t, w, a) + qf.M(q - t, w, a))) / q[1]


def fit_th(x, k=None, amax=None, starts=(-3.0, -1.0, 1.0, 3.0), return_all=False):
    """Q-MAD (k=None) or WQ-MAD fit with |alpha| <= amax (None: |theta| <= TH_EDGE).
    Returns xi, w, alpha, cost, theta and, if return_all, the per-start results."""
    x = np.asarray(x, float)
    b, q = qf.sample_b(x, k)
    lb = np.log(b); w0 = np.log(x).std()
    thmax = TH_EDGE if amax is None else np.arctan(amax)
    res = []
    for a0 in starts:
        r = least_squares(lambda t: np.log(B_th(np.exp(t[0]), t[1], k)) - lb, [np.log(w0), np.arctan(a0)],
                          bounds=([-np.inf, -thmax], [np.inf, thmax]), method='trf',
                          xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
        res.append(r)
    best = min(res, key=lambda r: r.cost)
    w, th = np.exp(best.x[0]), best.x[1]
    xi = np.log(q[1]) - w * zq_th(th)[1]
    out = (xi, w, np.tan(th), best.cost, th)
    return (out, res) if return_all else out


def jac(w, th, k=None, param='alpha', e=1e-6):
    """3x2 Jacobian of log B with respect to (log w, alpha) or (log w, theta)."""
    def f(lw, t):
        return np.log(B_th(np.exp(lw), t if param == 'theta' else np.arctan(t), k))
    p2 = th if param == 'theta' else np.tan(th)
    lw = np.log(w)
    c1 = (f(lw + e, p2) - f(lw - e, p2)) / (2 * e)
    h = e * max(1.0, abs(p2)) if param == 'alpha' else e
    if param == 'theta' and p2 + h > np.pi / 2:
        c2 = (f(lw, p2) - f(lw, p2 - 2 * h)) / (2 * h)
    elif param == 'theta' and p2 - h < -np.pi / 2:
        c2 = (f(lw, p2 + 2 * h) - f(lw, p2)) / (2 * h)
    else:
        c2 = (f(lw, p2 + h) - f(lw, p2 - h)) / (2 * h)
    return np.column_stack([c1, c2])


def profile_cost(x, a_values, k=None):
    """Least-squares criterion minimized over w with the shape held fixed."""
    b, _ = qf.sample_b(np.asarray(x, float), k); lb = np.log(b); w0 = np.log(x).std()
    out = []
    for a in a_values:
        th = np.arctan(a) if np.isfinite(a) else np.sign(a) * TH_EDGE
        r = least_squares(lambda t: np.log(B_th(np.exp(t[0]), th, k)) - lb, [np.log(w0)], xtol=1e-12, ftol=1e-12)
        out.append(r.cost)
    return np.array(out)
