"""Revision: rolling out-of-sample comparison of minimum-variance and minimum-MAD portfolios of the nine
sector ETFs (long-only, fully invested).

At each rebalancing date the weights are estimated from a trailing window of gross returns and held
over the next period(s); the realized portfolio returns are out of sample.
  hist : sample covariance (minimum variance) and the Konno-Yamazaki LP on the window returns (minimum MAD)
  model: multivariate log-skew-normal fitted to the window (Section 7.1); exact covariance and the LP on
         40,000 simulated scenarios
Reported: out-of-sample SD and MAD (about the mean) of simple returns, the gaps
  MAD gap = 100 {MAD(var. strategy)/MAD(MAD strategy) - 1},  SD gap = 100 {SD(MAD strategy)/SD(var. strategy) - 1},
average turnover between the two strategies, and 95% circular-block-bootstrap intervals for the gaps.
Usage: python3 rev_oos.py OUTDIR
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import portfolio as pf
import rev_portfolio as rp
from load import log_returns

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
SECT = pf.SECTORS
DESIGNS = [  # horizon, window, holding periods per rebalancing, model-based too?
    ('weekly', 260, 4, False),
    ('monthly', 60, 1, False),
    ('monthly', 120, 1, True),
    ('quarterly', 40, 1, True),
]


def cbb_ci(a, b, stat, B=2000, rng=None):
    """Circular block bootstrap interval for stat(a, b) of paired series."""
    n = len(a); ell = int(np.ceil(n ** (1 / 3)))
    vals = []
    for _ in range(B):
        st = rng.integers(0, n, int(np.ceil(n / ell)))
        idx = ((st[:, None] + np.arange(ell)[None, :]) % n).ravel()[:n]
        vals.append(stat(a[idx], b[idx]))
    return np.quantile(vals, [0.025, 0.975])


def mad(p):
    return np.mean(np.abs(p - p.mean()))


def run():
    rng = np.random.default_rng(99)
    rows, series = [], {}
    for h, win, hold, model in DESIGNS:
        Y = log_returns(h)[SECT]
        X = np.exp(Y.values); dates = Y.index
        strat = {'hist': ([], []), 'model': ([], [])}
        out_dates, tv = [], {'hist': [], 'model': []}
        prev = {}
        for t0 in range(win, len(X), hold):
            Xw = X[t0 - win:t0]
            ws = {'hist': (pf.min_var(np.cov(Xw, rowvar=False)), rp.min_mad_dual(Xw))}
            if model:
                cal = pf.calibrate(np.log(Xw))
                xi, w, al, dd, Ob, _ = cal
                _, C = pf.exact_cov(xi, w, dd, Ob)
                ws['model'] = (pf.min_var(C), rp.min_mad_dual(pf.simulate(xi, w, dd, Ob, 40_000, rng)))
            Xh = X[t0:t0 + hold]
            for key, (wv, wm) in ws.items():
                strat[key][0].extend(Xh @ wv - 1); strat[key][1].extend(Xh @ wm - 1)
                tv[key].append(0.5 * np.abs(wv - wm).sum())
            out_dates.extend(dates[t0:t0 + hold])
        out_dates = pd.DatetimeIndex(out_dates)
        for key in (['hist', 'model'] if model else ['hist']):
            pv, pm = np.array(strat[key][0]), np.array(strat[key][1])
            series[f'{h}_{win}_{key}'] = pd.DataFrame({'date': out_dates, 'minvar': pv, 'minmad': pm})
            for sub, mask in [('all', np.ones(len(pv), bool)),
                              ('excl. 2008, 2020', ~out_dates.year.isin([2008, 2020]))]:
                a, b = pv[mask], pm[mask]
                gmad = lambda a, b: 100 * (mad(a) / mad(b) - 1)
                gsd = lambda a, b: 100 * (b.std() / a.std() - 1)
                ci_m = cbb_ci(a, b, gmad, rng=rng); ci_s = cbb_ci(a, b, gsd, rng=rng)
                rows.append(dict(h=h, window=win, method=key, sample=sub, n_oos=len(a),
                                 start=str(out_dates[mask][0].date()), end=str(out_dates[mask][-1].date()),
                                 sd_minvar=a.std(), sd_minmad=b.std(), mad_minvar=mad(a), mad_minmad=mad(b),
                                 gap_mad=gmad(a, b), gap_mad_lo=ci_m[0], gap_mad_hi=ci_m[1],
                                 gap_sd=gsd(a, b), gap_sd_lo=ci_s[0], gap_sd_hi=ci_s[1],
                                 turnover_between=100 * np.mean(tv[key]), corr=np.corrcoef(a, b)[0, 1]))
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, 'rev_oos.csv'), index=False)
    pd.concat(series, names=['design']).to_csv(os.path.join(OUT, 'rev_oos_returns.csv'))


if __name__ == '__main__':
    run()
