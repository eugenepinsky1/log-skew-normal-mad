"""Out-of-sample VaR/ES backtest: log-normal vs log-skew-normal forecasts of simple returns.

Rolling windows (120 months / 40 quarters). In each window both models are fitted to log-returns by
maximum likelihood; next-period VaR and ES of the simple return are computed in closed form
(log-normal; Corollary 2(d) for the log-skew-normal). Backtests: exceedance rate with the Kupiec
test, and the Acerbi-Szekely Z2 statistic for ES with p-values by simulation under each model.
"""
import os, json
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, chi2, skewnorm
from load import log_returns, TICKERS
from portfolio import fit_sn, SECTORS
from qmad_lsn import Phi2_neg
from lsn import sn_cdf, lsn_moment, delta_of

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = (0.05, 0.025)


def ln_risk(m, s, p):
    zp = norm.ppf(p)
    return np.exp(m + s * zp) - 1, np.exp(m + s * s / 2) * norm.cdf(zp - s) / p - 1


def lsn_risk(xi, w, a, p):
    zp = brentq(lambda z: sn_cdf(z, a) - p, -30, 30, xtol=1e-13)
    d = delta_of(a)
    mu = lsn_moment(1, xi, w, a)
    es = (mu - 2 * np.exp(xi + w * w / 2) * Phi2_neg(w - zp, d * w, d)) / p - 1
    return np.exp(xi + w * zp) - 1, es


def series():
    out = {}
    for h, win in [('monthly', 120), ('quarterly', 40)]:
        L = log_returns(h)
        L['EW'] = np.log(np.exp(L[SECTORS]).mean(axis=1))      # equal-weight sector portfolio, rebalanced each period
        out[h] = (L, win)
    return out


def run():
    recs = []
    for h, (L, win) in series().items():
        for tk in TICKERS + ['EW']:
            y = L[tk].values
            for t in range(win, len(y)):
                ywin = y[t - win:t]
                m, s = ywin.mean(), ywin.std(ddof=1)
                xi, w, a = fit_sn(ywin)
                r = np.exp(y[t]) - 1
                rec = dict(h=h, tk=tk, t=t, r=r, m=m, s=s, xi=xi, w=w, a=a)
                for p in LEVELS:
                    rec[f'var_ln_{p}'], rec[f'es_ln_{p}'] = ln_risk(m, s, p)
                    rec[f'var_lsn_{p}'], rec[f'es_lsn_{p}'] = lsn_risk(xi, w, a, p)
                recs.append(rec)
            print(h, tk, flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(HERE, '..', 'results', 'backtest_forecasts.csv'), index=False)
    return df


def kupiec(x, n, p):
    if x == 0:
        return chi2.sf(-2 * n * np.log(1 - p), 1)
    phat = x / n
    lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - phat) - x * np.log(phat))
    return chi2.sf(lr, 1)


def z2(r, var, es, p):
    """Acerbi-Szekely Z2 = sum r_t I_t / (T p |ES_t|) + 1, with losses as negative returns.
    Z2 < 0 means realized tail losses exceed the forecast ES (risk underestimated)."""
    I = r < var
    return np.sum(r * I / (len(r) * p * np.abs(es))) + 1


def z2_pvalue(df, model, p, B, rng):
    """P(Z2 <= observed) when returns are drawn from the forecast distributions themselves."""
    obs = z2(df.r.values, df[f'var_{model}_{p}'].values, df[f'es_{model}_{p}'].values, p)
    sims = np.empty(B)
    for b in range(B):
        if model == 'ln':
            rs = np.exp(df.m.values + df.s.values * rng.standard_normal(len(df))) - 1
        else:
            z = skewnorm.rvs(df.a.values, random_state=rng)
            rs = np.exp(df.xi.values + df.w.values * z) - 1
        sims[b] = z2(rs, df[f'var_{model}_{p}'].values, df[f'es_{model}_{p}'].values, p)
    return obs, (1 + np.sum(sims <= obs)) / (B + 1)


def summarize(df, B=2000, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for h in ['monthly', 'quarterly']:
        for grp, sel in [('funds', df.tk.isin(TICKERS)), ('EW', df.tk == 'EW')]:
            d = df[(df.h == h) & sel]
            for p in LEVELS:
                for model in ['ln', 'lsn']:
                    x = int(np.sum(d.r.values < d[f'var_{model}_{p}'].values)); n = len(d)
                    zobs, zp = z2_pvalue(d, model, p, B, rng)
                    rows.append(dict(h=h, group=grp, p=p, model=model, n=n, exc=x, rate=x / n,
                                     kupiec_p=kupiec(x, n, p), z2=zobs, z2_p=zp))
                    print(rows[-1], flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(HERE, '..', 'results', 'backtest_summary.csv'), index=False)
    return s


if __name__ == '__main__':
    import sys
    df = run() if 'fit' in sys.argv or not os.path.exists(os.path.join(HERE, '..', 'results', 'backtest_forecasts.csv')) \
        else pd.read_csv(os.path.join(HERE, '..', 'results', 'backtest_forecasts.csv'))
    summarize(df)
