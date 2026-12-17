"""Numerical checks for the theory in Sections 3-4.

(1) Owen-T form of the bivariate normal CDF, with the cases h = 0 and k = 0.
(2) First-order term of r(w, a) = MAD/SD as w -> 0 (closed form vs finite differences).
(3) Shape of the band: where sup_a r and min_a r are attained, and the limits as w -> infinity.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import special, optimize
from scipy.stats import norm, multivariate_normal
from lsn import delta_of, sn_cdf

phi, Phi, T = norm.pdf, norm.cdf, special.owens_t


def Phi2_owen(h, k, rho):
    """P(U<=h, V<=k), corr rho, via Owen (1956); exact cases for h=0, k=0 and |rho|=1."""
    if rho >= 1:
        return Phi(min(h, k))
    if rho <= -1:
        return max(0.0, Phi(h) + Phi(k) - 1)
    s = np.sqrt(1 - rho * rho)
    if h == 0 and k == 0:
        return 0.25 + np.arcsin(rho) / (2 * np.pi)
    Th = np.sign(k) / 4 if h == 0 else T(h, (k - rho * h) / (h * s))
    Tk = np.sign(h) / 4 if k == 0 else T(k, (h - rho * k) / (k * s))
    beta = 0.0 if (h * k > 0 or (h * k == 0 and h + k >= 0)) else 0.5
    return 0.5 * (Phi(h) + Phi(k)) - Th - Tk - beta


def ratio(w, a):
    """MAD/SD of LSN(0, w, a); a = +-inf allowed (half-normal log-return)."""
    d = np.sign(a) if np.isinf(a) else delta_of(a)
    m1 = 2 * np.exp(w * w / 2) * Phi(d * w)
    m2 = 2 * np.exp(2 * w * w) * Phi(2 * d * w)
    sd = np.sqrt(m2 - m1 * m1)
    c = np.log(m1) / w
    Fc = (2 * Phi(c) - 1 if d > 0 else 2 * Phi(c)) if np.isinf(a) else sn_cdf(c, a)
    Fc = max(Fc, 0.0) if not np.isinf(a) else (max(2 * Phi(c) - 1, 0) if d > 0 else min(2 * Phi(c), 1))
    up = 2 * np.exp(w * w / 2) * Phi2_owen(w - c, d * w, d)
    return 2 * (up - m1 * (1 - Fc)) / sd


def sn_moments(a):
    d = delta_of(a) if not np.isinf(a) else np.sign(a)
    m = np.sqrt(2 / np.pi) * d
    return d, m, 1.0, np.sqrt(2 / np.pi) * d * (3 - d * d)   # E Z, E Z^2, E Z^3


def first_order(a):
    """r(w,a) = r0(a) + w r1(a) + O(w^2): closed forms."""
    d, m, m2, m3 = sn_moments(a)
    s0 = np.sqrt(1 - m * m)
    F = sn_cdf(m, a) if not np.isinf(a) else (2 * Phi(m) - 1 if a > 0 else 2 * Phi(m))
    # E[Z 1{Z>m}] and E[Z^2 1{Z>m}]
    e1 = 2 * phi(m) * Phi(a * m) + np.sqrt(2 / np.pi) * d * (1 - Phi(np.sqrt(1 + a * a) * m)) if not np.isinf(a) else None
    e2 = (1 - F) + 2 * m * phi(m) * Phi(a * m) + a * np.exp(-(1 + a * a) * m * m / 2) / (np.pi * (1 + a * a))
    mad0 = 2 * (e1 - m * (1 - F))                       # E|Z - m|
    r0 = mad0 / s0
    # W0 = Z - m, W1 = (Z^2 - 1)/2 ;  d/dw E|W0 + w W1| = E[sgn(W0) W1]
    ESW1 = 0.5 * ((2 * e2 - 1) - (1 - 2 * F))           # E[sgn(Z-m)(Z^2-1)]/2
    cov = 0.5 * (m3 - m * m2)
    r1 = ESW1 / s0 - r0 * cov / s0 ** 2
    return r0, r1


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    err = 0
    for _ in range(4000):
        h, k = rng.normal(0, 2, 2)
        if rng.random() < .15: h = 0.0
        if rng.random() < .15: k = 0.0
        rho = rng.uniform(-.999, .999)
        ref = multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([h, k])
        err = max(err, abs(Phi2_owen(h, k, rho) - ref))
    print(f'(1) max |Owen form - mvn cdf| over 4000 cases (incl. h=0/k=0): {err:.2e}')
    from lsn import lsn_ratio
    print('    ratio() vs lsn_ratio():', max(abs(ratio(w, a) - lsn_ratio(w, a)) for w in [.05, .3, 1] for a in [-5, -.5, 0, 2, 20]))

    print('(2) first-order term r1(a): closed form vs finite difference')
    for a in [-1e4, -5, -1, 0, 1, 2.5, 3.3, 5, 20]:
        r0, r1 = first_order(a)
        h = 1e-4
        fd = (ratio(h, a) - ratio(-h, a)) / (2 * h) if True else None
        print(f'    a={a:8}: r0={r0:.6f}  r1={r1:+.5f}  fd={fd:+.5f}  r(0+)={ratio(1e-6, a):.6f}')
    amin = optimize.minimize_scalar(lambda a: first_order(a)[0], bounds=(0.5, 10), method='bounded').x
    print(f'    min of r0 at a={amin:.3f}: r0={first_order(amin)[0]:.6f} r1={first_order(amin)[1]:+.5f}')
    print(f'    a->-inf: r0={first_order(-1e8)[0]:.6f} r1={first_order(-1e8)[1]:+.5f}')

    print('(3) band: argmax/argmin over a (fine grid incl. +-inf)')
    A = np.concatenate([[-np.inf], -np.logspace(3, -2, 300), [0.0], np.logspace(-2, 3, 300), [np.inf]])
    for w in [0.05, 0.2, 0.5, 0.75, 0.9, 1, 1.2, 1.5, 2, 3, 5, 8]:
        r = np.array([ratio(w, a) for a in A])
        i, j = np.nanargmax(r), np.nanargmin(r)
        print(f'    w={w:4}: sup={r[i]:.5f} at a={A[i]:9.3g}   r(-inf)={r[0]:.5f}  min={r[j]:.5f} at a={A[j]:9.3g}  r(LN)={ratio(w,0):.5f} r(+inf)={r[-1]:.5f}')
