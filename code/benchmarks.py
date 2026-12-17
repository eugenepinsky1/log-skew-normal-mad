"""Benchmark VaR/ES forecasts against which the log-skew-normal is compared (same rolling windows).

Models (all for the next-period simple return):
  HS     historical simulation: empirical quantile of the window's simple returns, ES = mean beyond it;
  CF     Cornish-Fisher quantile of the log-return (window skewness and excess kurtosis), ES by integrating
         the quantile function;
  ST     Azzalini skew-t fitted to window log-returns by ML; VaR and ES by numerical integration
         (the log-skew-t has no finite mean, but the lower-tail ES of the simple return is finite);
  GST    GARCH(1,1) with Hansen skew-t innovations (monthly only);
  GN, GSN  GARCH(1,1) with normal / skew-normal innovations (monthly; FF5 only, the ETF versions are in
         backtest_garch_forecasts.csv).
Usage: python3 benchmarks.py etf|ff5
"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import optimize, stats
from scipy.stats import norm, t as tdist
from fitting import nll_st
from portfolio import fit_sn
from backtest import ln_risk, lsn_risk, LEVELS, series
from load import TICKERS

warnings.filterwarnings('ignore')
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
TG = np.linspace(np.arcsinh(-600 / 40), np.arcsinh(60 / 40), 20001)
UG = 40 * np.sinh(TG)                                   # grid for the standardized skew-t variable


def hs(r, p):
    q = np.quantile(r, p); return q, r[r <= q].mean()


def es_from_ppf(ppf_log, p, n=400):
    """VaR and ES of exp(Y)-1 from the quantile function of Y, integrating over u in (0, p)."""
    u = p * np.exp(np.linspace(np.log(1e-7), 0, n))
    v = np.exp(ppf_log(u))
    es = np.trapezoid(v, u) / p + np.exp(ppf_log(np.array([1e-7])))[0] * 1e-7 / p
    return np.exp(ppf_log(np.array([p])))[0] - 1, es - 1


def cf(y, p):
    m, s = y.mean(), y.std(ddof=1); S, K = stats.skew(y), stats.kurtosis(y)
    def ppf(u):
        z = norm.ppf(u)
        return m + s * (z + (z ** 2 - 1) * S / 6 + (z ** 3 - 3 * z) * K / 24 - (2 * z ** 3 - 5 * z) * S ** 2 / 36)
    return es_from_ppf(ppf, p)


def fit_st(y):
    m, s = y.mean(), y.std(); z = (y - m) / s
    nub = (np.log(2.05), np.log(200))
    best = min((optimize.minimize(nll_st, st, args=(z,), method='L-BFGS-B',
                                  bounds=[(-5, 5), (-3, 3), (-30, 30), nub])
                for st in [[0, 0, 0, np.log(5)], [0.6, 0.1, -1, np.log(5)], [-0.6, 0.1, 1, np.log(5)],
                           [1.0, 0.2, -3, np.log(8)]]), key=lambda r: r.fun)
    xi, lw, a, lnu = best.x
    return m + s * xi, s * np.exp(lw), a, np.exp(lnu)


def st_risk(xi, w, a, nu, levels):
    g = 2 * tdist.pdf(UG, nu) * tdist.cdf(a * UG * np.sqrt((nu + 1) / (nu + UG ** 2)), nu + 1)
    du = np.diff(UG)
    F = np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * du)]); F /= F[-1]
    yv = xi + w * UG
    E = np.concatenate([[0], np.cumsum(0.5 * (np.exp(yv[1:]) * g[1:] + np.exp(yv[:-1]) * g[:-1]) * du)])
    out = {}
    for p in levels:
        uq = np.interp(p, F, UG); yq = xi + w * uq
        out[p] = (np.exp(yq) - 1, np.interp(uq, UG, E) / p - 1)
    return out


def garch_all(yw):
    from arch import arch_model
    out = {}
    x = 100 * yw
    try:
        r = arch_model(x, mean='Constant', vol='GARCH', p=1, q=1, dist='skewt').fit(disp='off')
        mu = r.params['mu'] / 100; sig = np.sqrt(r.forecast(horizon=1).variance.values[-1, 0]) / 100
        eta, lam = r.params['eta'], r.params['lambda']; d = r.model.distribution
        if not np.isfinite(sig) or r.convergence_flag != 0: raise ValueError
        for p in LEVELS:
            out[('gst', p)] = es_from_ppf(lambda u: mu + sig * d.ppf(u, [eta, lam]), p)
    except Exception:
        for p in LEVELS: out[('gst', p)] = (np.nan, np.nan)
    try:
        r = arch_model(x, mean='Constant', vol='GARCH', p=1, q=1, dist='normal').fit(disp='off')
        mu = r.params['mu'] / 100; sig = np.sqrt(r.forecast(horizon=1).variance.values[-1, 0]) / 100
        e = r.std_resid; ok = np.isfinite(sig) and r.convergence_flag == 0
    except Exception:
        ok = False
    if not ok:
        mu, sig = yw.mean(), yw.std(ddof=1); e = (yw - yw.mean()) / yw.std(ddof=1)
    e = e[np.isfinite(e)]; e = (e - e.mean()) / e.std(); xe, we, ae = fit_sn(e)
    for p in LEVELS:
        out[('gn', p)] = ln_risk(mu, sig, p)
        out[('gsn', p)] = lsn_risk(mu + sig * xe, sig * we, ae, p)
    return out


def run(universe):
    if universe == 'etf':
        S = series(); sets = [(h, S[h][0], S[h][1], TICKERS + ['EW']) for h in ['monthly', 'quarterly']]
    else:
        from second_universe import load, IND
        D = load(); sets = [('monthly', D['monthly'], 120, IND), ('quarterly', D['quarterly'], 40, IND)]
    recs = []
    for h, L, win, tks in sets:
        for tk in tks:
            y = L[tk].values
            for t in range(win, len(y)):
                yw = y[t - win:t]; rw = np.expm1(yw)
                rec = dict(h=h, tk=tk, t=t, r=np.expm1(y[t]))
                st = st_risk(*fit_st(yw), LEVELS)
                for p in LEVELS:
                    rec[f'var_hs_{p}'], rec[f'es_hs_{p}'] = hs(rw, p)
                    rec[f'var_cf_{p}'], rec[f'es_cf_{p}'] = cf(yw, p)
                    rec[f'var_st_{p}'], rec[f'es_st_{p}'] = st[p]
                if h == 'monthly':
                    g = garch_all(yw)
                    for p in LEVELS:
                        rec[f'var_gst_{p}'], rec[f'es_gst_{p}'] = g[('gst', p)]
                        if universe == 'ff5':
                            rec[f'var_gn_{p}'], rec[f'es_gn_{p}'] = g[('gn', p)]
                            rec[f'var_gsn_{p}'], rec[f'es_gsn_{p}'] = g[('gsn', p)]
                recs.append(rec)
            print(universe, h, tk, flush=True)
    df = pd.DataFrame(recs); df.to_csv(os.path.join(RES, f'bench_{universe}_forecasts.csv'), index=False)


if __name__ == '__main__':
    run(sys.argv[1])
