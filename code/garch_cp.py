"""(a) Log-normality tests on GARCH(1,1)-standardized daily and weekly log-returns.
(b) Skewness of log-returns in the centred parametrization (CP): Wald CI from the CP Hessian
    and nonparametric bootstrap percentile CI (monthly and quarterly)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats, optimize
from arch import arch_model
from load import TICKERS, log_returns
from fitting import standardize, lr_sn, lr_st, nll_sn

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
GMAX = 0.99527


def cp_to_dp(mu, sig, g):
    c = np.sign(g) * (2 * abs(g) / (4 - np.pi)) ** (1 / 3)
    mz = c / np.sqrt(1 + c * c)
    d = mz * np.sqrt(np.pi / 2)
    w = sig / np.sqrt(1 - mz * mz)
    return mu - w * mz, w, d / np.sqrt(1 - d * d)


def nll_cp(p, z):
    mu, ls, g = p
    if abs(g) >= GMAX:
        return 1e10
    xi, w, a = cp_to_dp(mu, np.exp(ls), g)
    return nll_sn([xi, np.log(w), a], z)


def gamma_of(a):
    d = a / np.sqrt(1 + a * a); m = np.sqrt(2 / np.pi) * d
    return (4 - np.pi) / 2 * m ** 3 / (1 - m * m) ** 1.5


def fit_cp(x):
    z = standardize(x)
    best = min((optimize.minimize(nll_cp, [0, 0, g0], args=(z,), method='Nelder-Mead',
                                  options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000)) for g0 in [-.5, 0, .5]),
               key=lambda r: r.fun)
    p = best.x
    h = np.array([1e-4, 1e-4, 1e-4]); H = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            ei, ej = np.eye(3)[i] * h[i], np.eye(3)[j] * h[j]
            H[i, j] = (nll_cp(p + ei + ej, z) - nll_cp(p + ei - ej, z) - nll_cp(p - ei + ej, z)
                       + nll_cp(p - ei - ej, z)) / (4 * h[i] * h[j])
    try:
        se = np.sqrt(np.linalg.inv(H)[2, 2])
    except Exception:
        se = np.nan
    return p[2], se


def boot_gamma(x, B, rng):
    out = []
    for _ in range(B):
        z = standardize(rng.choice(x, len(x)))
        _, a = lr_sn(z)
        out.append(gamma_of(a))
    return np.quantile(out, [.025, .975])


if __name__ == '__main__':
    rows = []
    for h in ['daily', 'weekly']:
        X = log_returns(h)
        for t in TICKERS:
            am = arch_model(100 * X[t].values, mean='Constant', vol='GARCH', p=1, q=1, dist='normal')
            r = am.fit(disp='off')
            e = r.std_resid[~np.isnan(r.std_resid)]
            lr1, a1 = lr_sn(standardize(e)); lr2, a2, nu = lr_st(standardize(e))
            rows.append(dict(h=h, tk=t, skew_raw=stats.skew(X[t].values), skew_resid=stats.skew(e), a_sn=a1,
                             p_sn=stats.chi2.sf(lr1, 1), a_st=a2, nu=nu, p_st=stats.chi2.sf(lr2, 1),
                             persistence=r.params['alpha[1]'] + r.params['beta[1]']))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'garch_tests.csv'), index=False)
    rng = np.random.default_rng(5); rows = []
    for h in ['monthly', 'quarterly']:
        X = log_returns(h)
        for t in TICKERS:
            x = X[t].values; g, se = fit_cp(x); lo, hi = boot_gamma(x, B, rng)
            rows.append(dict(h=h, tk=t, gamma_cp=g, se=se, wald_lo=max(g - 1.96 * se, -GMAX),
                             wald_hi=min(g + 1.96 * se, GMAX), boot_lo=lo, boot_hi=hi))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'cp_ci.csv'), index=False)
