"""Check every closed form in lsn.py against numerical integration / simulation."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import integrate
from lsn import *

def quad_mad(xi, w, a):
    mu, _ = lsn_mean_sd(xi, w, a)
    c = (np.log(mu) - xi) / w
    f = lambda z: abs(np.exp(xi + w * z) - mu) * 2 * phi(z) * Phi(a * z)
    q = lambda lo, hi: integrate.quad(f, lo, hi, epsabs=0, epsrel=1e-12, limit=200)[0]
    return q(-12, c) + q(c, 14)

def quad_moment(t, xi, w, a):
    f = lambda z: np.exp(t * (xi + w * z)) * 2 * phi(z) * Phi(a * z)
    return integrate.quad(f, -12, 14, epsabs=0, epsrel=1e-12, limit=200)[0]

grid = [(xi, w, a) for xi in (-0.5, 0, 0.3) for w in (0.01, 0.05, 0.2, 0.5, 1.0, 1.5)
        for a in (-20, -5, -1, -0.3, 0, 0.3, 1, 5, 20)]
e_mad = max(abs(lsn_mad(*g) - quad_mad(*g)) / quad_mad(*g) for g in grid)
e_m = max(abs(lsn_moment(t, *g) - quad_moment(t, *g)) / quad_moment(t, *g) for g in grid for t in (1, 2))
print(f'MAD closed form vs quadrature, {len(grid)} cases: max rel. error {e_mad:.1e}')
print(f'E[X], E[X^2] closed form vs quadrature:           max rel. error {e_m:.1e}')
e_ln = max(abs(lsn_mad(xi, w, 0) - lognormal_mad(xi, w)) / lognormal_mad(xi, w)
           for xi in (-0.5, 0, 0.3) for w in (0.01, 0.2, 1.0, 1.5))
print(f'a = 0 reduces to the log-normal MAD:              max rel. error {e_ln:.1e}')
# Monte Carlo check of MAD and SD
rng = np.random.default_rng(1)
xi, w, a = 0.01, 0.12, -3.0
d = delta_of(a); u0, u1 = np.abs(rng.standard_normal(4_000_000)), rng.standard_normal(4_000_000)
X = np.exp(xi + w * (d * u0 + np.sqrt(1 - d * d) * u1))
mu, sd = lsn_mean_sd(xi, w, a)
print(f'Monte Carlo (4e6 draws): MAD {np.mean(np.abs(X - X.mean())):.6f} vs {lsn_mad(xi, w, a):.6f};'
      f' SD {X.std():.6f} vs {sd:.6f}')
# small-volatility limit: LSN ratio -> SN ratio
for a in (-5, -1, 0.5, 3):
    print(f'  w -> 0 limit, a = {a:>4}: LSN ratio at w = 1e-4 {lsn_ratio(1e-4, a):.6f}, SN ratio {sn_ratio(a):.6f}')
