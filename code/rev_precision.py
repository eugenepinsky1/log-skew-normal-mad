"""Revision: accuracy of the double-precision MAD and MAD/SD formulas over a broad grid, against
30-digit (mpmath) quadrature, and the same closed form evaluated in 30-digit arithmetic.
Usage: python3 rev_precision.py OUTDIR"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import mpmath as mp
import lsn
import qmad_fast as qf

mp.mp.dps = 30
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'


def mp_truth(w, a):
    """MAD, SD and MAD/SD of LSN(0, w, a) in 30-digit arithmetic. Moments from the closed MGF;
    the MAD by direct quadrature of E|X - mu| over the skew-normal density (no use of Theorem 1)."""
    w, a = mp.mpf(w), mp.mpf(a)
    d = a / mp.sqrt(1 + a * a)
    mu = 2 * mp.exp(w * w / 2) * mp.ncdf(d * w)
    m2 = 2 * mp.exp(2 * w * w) * mp.ncdf(2 * d * w)
    sd = mp.sqrt(m2 - mu * mu)
    c = mp.log(mu) / w
    f = lambda z: abs(mp.exp(w * z) - mu) * 2 * mp.npdf(z) * mp.ncdf(a * z)
    lo, hi = -40, w + 40
    pts = sorted(set([mp.mpf(lo), c, mp.mpf(0), mp.mpf(hi), w] +
                     ([5 / abs(a), -5 / abs(a)] if a != 0 else [])))
    pts = [p for p in pts if lo <= p <= hi]
    mad = mp.quad(f, pts, maxdegree=10)
    return mad, sd, mad / sd


def mp_formula(w, a):
    """Theorem 1 evaluated in 30-digit arithmetic (Phi_2 by one-dimensional quadrature)."""
    w, a = mp.mpf(w), mp.mpf(a)
    d = a / mp.sqrt(1 + a * a)
    mu = 2 * mp.exp(w * w / 2) * mp.ncdf(d * w)
    c = mp.log(mu) / w
    s = mp.sqrt(1 - d * d)
    def Phi2(h, k, r):
        # breakpoints at 0 and at the step of the inner CDF, u = k / r (steep when |r| is close to 1)
        pts = sorted(set([p for p in ([mp.mpf(0)] + ([k / r] if r != 0 else [])) if p < h]))
        return mp.quad(lambda u: mp.npdf(u) * mp.ncdf((k - r * u) / s), [-mp.inf] + pts + [h], maxdegree=10)
    Fz = 2 * Phi2(c, 0, -d) if True else None   # SN cdf: F_Z(c) = 2 Phi_2(c, 0; -delta)
    return 2 * (2 * mp.exp(w * w / 2) * Phi2(w - c, d * w, d) - mu * (1 - Fz))


rows = []
W = [1e-4, 1e-3, 0.01, 0.1, 0.5, 1, 2, 3, 5, 7, 10]
A = [-1000, -100, -10, -2, -0.5, 0, 0.5, 2, 10, 100, 1000]
for w in W:
    for a in A:
        mad, sd, r = mp_truth(w, a)
        m1 = lsn.lsn_mad(0.0, w, a)                                   # SciPy bivariate normal CDF
        mu = lsn.lsn_moment(1, 0.0, w, a)
        m2 = qf.M(np.array([mu]), w, a)[0]                            # Owen-T form (Remark 1)
        _, sd_d = lsn.lsn_mean_sd(0.0, w, a)
        mf = mp_formula(w, a) if abs(a) < 1000 else mp.nan
        rel = lambda x, y: float(abs((mp.mpf(x) - y) / y)) if x == x else np.nan
        rows.append(dict(w=w, a=a, mad=float(mad), r=float(r),
                         err_mad_scipy=rel(m1, mad), err_mad_owen=rel(m2, mad),
                         err_sd=rel(sd_d, sd), err_r_owen=rel(m2 / sd_d, r),
                         err_formula_mp=float(abs((mf - mad) / mad)) if mf == mf else np.nan))
        print({k: (f'{v:.2e}' if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'rev_precision.csv'), index=False)
