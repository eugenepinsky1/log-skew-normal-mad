"""Second universe: the five Fama-French value-weighted U.S. industry portfolios, monthly 1926-07 to 2020-02
(data/FF5_industries_vw_monthly.csv, from the Kenneth French Data Library via a public GitHub mirror).

Repeats, with the same code: (1) skewness and the LR test of log-normality with a pivotal bootstrap
(B = 2000); (2) in-sample 5% ES of LN and LSN against the empirical ES; (3) the rolling VaR/ES backtest
with the date-block bootstrap of backtest_ext.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from fitting import standardize, lr_sn, null_lr
from portfolio import fit_sn
from backtest import ln_risk, lsn_risk, kupiec, z2, LEVELS
from backtest_ext import block_boot
from lsn import lognormal_simple_skew

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
B = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 2000
IND = ['Cnsmr', 'Manuf', 'HiTec', 'Hlth', 'Other']


def load():
    d = pd.read_csv(os.path.join(HERE, '..', 'data', 'FF5_industries_vw_monthly.csv'))
    d.index = pd.to_datetime(d.Date.astype(str), format='%Y%m') + pd.offsets.MonthEnd(0)
    L = np.log1p(d[IND] / 100)
    Lq = L.resample('QE').sum()[L.resample('QE').count().min(axis=1) == 3]
    La = L.resample('YE').sum()[L.resample('YE').count().min(axis=1) == 12]
    return {'monthly': L, 'quarterly': Lq, 'annual': La}


def es_emp(r, p=0.05):
    k = max(1, int(np.floor(p * len(r)))); return np.sort(r)[:k].mean()


if __name__ == '__main__':
    rng = np.random.default_rng(31); data = load(); rows = []
    for h, L in data.items():
        n = len(L); nul = null_lr(n, B, rng)
        for tk in IND:
            y = L[tk].values; lr, a = lr_sn(standardize(y)); xi, w, al = fit_sn(y)
            r = np.expm1(y)
            rows.append(dict(h=h, tk=tk, n=n, skew_log=stats.skew(y), skew_simple=stats.skew(r),
                             ln_implied=lognormal_simple_skew(y.std()), a_sn=al, p_chi2=stats.chi2.sf(lr, 1),
                             p_boot=(1 + (nul >= lr).sum()) / (B + 1), es_emp=es_emp(r),
                             es_ln=ln_risk(y.mean(), y.std(ddof=1), .05)[1], es_lsn=lsn_risk(xi, w, al, .05)[1]))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'ff5_tests.csv'), index=False)
    # rolling backtest
    recs = []
    for h, win in [('monthly', 120), ('quarterly', 40)]:
        L = data[h]
        for tk in IND:
            y = L[tk].values
            for t in range(win, len(y)):
                yw = y[t - win:t]; m, s = yw.mean(), yw.std(ddof=1); xi, w, a = fit_sn(yw)
                rec = dict(h=h, tk=tk, t=t, r=np.expm1(y[t]), m=m, s=s, xi=xi, w=w, a=a)
                for p in LEVELS:
                    rec[f'var_ln_{p}'], rec[f'es_ln_{p}'] = ln_risk(m, s, p)
                    rec[f'var_lsn_{p}'], rec[f'es_lsn_{p}'] = lsn_risk(xi, w, a, p)
                recs.append(rec)
            print('backtest', h, tk, flush=True)
    df = pd.DataFrame(recs); df.to_csv(os.path.join(RES, 'ff5_backtest_forecasts.csv'), index=False)
    out = []
    for h, blk in [('monthly', 12), ('quarterly', 4)]:
        d = df[df.h == h]
        for p in LEVELS:
            for r in block_boot(d, p, 10000, blk, rng):
                m = r['model']; x = int((d.r < d[f'var_{m}_{p}']).sum())
                r.update(h=h, p=p, n=len(d), kupiec_iid=kupiec(x, len(d), p)); out.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(out).to_csv(os.path.join(RES, 'ff5_backtest.csv'), index=False)
