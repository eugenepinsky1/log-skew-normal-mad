"""Out-of-sample 5% and 2.5% VaR/ES of the minimum-variance and equal-weight sector portfolios.

At each date: weights from the preceding window (minimum variance from the sample covariance of
gross returns, long-only; or equal weights); one-period-ahead VaR/ES of the portfolio simple return
under the multivariate log-normal (window mean and covariance of log-returns) and the multivariate
log-skew-normal (Section 8.1), each by simulation with S scenarios; realized portfolio return.
Backtest: exceedance rate, Kupiec test, Z2 with p-value by drawing returns from each forecast distribution.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from load import log_returns
from portfolio import SECTORS, calibrate, simulate, sim_lognormal, min_var
from backtest import kupiec, z2

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
S, KEEP, B = 20000, 2000, 2000
LEVELS = (0.05, 0.025)


def var_es(r, p):
    q = np.quantile(r, p); return q, r[r <= q].mean()


def main():
    rng = np.random.default_rng(99); recs = []; draws = {}
    for h, win in [('monthly', 120), ('quarterly', 40)]:
        Y = log_returns(h)[SECTORS].values; G = np.exp(Y)
        for t in range(win, len(Y)):
            Yw = Y[t - win:t]
            wts = {'MV': min_var(np.cov(np.exp(Yw), rowvar=False)), 'EW': np.full(9, 1 / 9)}
            xi, w, al, dd, Ob, shrink = calibrate(Yw)
            sims = {'lsn': simulate(xi, w, dd, Ob, S, rng), 'ln': sim_lognormal(Yw, S, rng)}
            for pf, wt in wts.items():
                rec = dict(h=h, t=t, pf=pf, r=G[t] @ wt - 1, shrink=shrink)
                for m, X in sims.items():
                    rp = X @ wt - 1
                    for p in LEVELS:
                        rec[f'var_{m}_{p}'], rec[f'es_{m}_{p}'] = var_es(rp, p)
                    draws[(h, pf, m, t)] = rng.choice(rp, KEEP)
                recs.append(rec)
            if t % 20 == 0:
                print(h, t, flush=True)
    df = pd.DataFrame(recs); df.to_csv(os.path.join(RES, 'portfolio_oos_forecasts.csv'), index=False)
    rows = []
    for (h, pf), d in df.groupby(['h', 'pf']):
        for p in LEVELS:
            for m in ['ln', 'lsn']:
                v, e = d[f'var_{m}_{p}'].values, d[f'es_{m}_{p}'].values
                x = int((d.r.values < v).sum()); zo = z2(d.r.values, v, e, p)
                D = np.stack([draws[(h, pf, m, t)] for t in d.t])          # T x KEEP
                sims = np.array([z2(D[np.arange(len(d)), rng.integers(0, KEEP, len(d))], v, e, p) for _ in range(B)])
                tail = d.r.values < v
                rows.append(dict(h=h, pf=pf, p=p, model=m, n=len(d), exc=x, rate=x / len(d), kupiec_p=kupiec(x, len(d), p),
                                 z2=zo, z2_p=(1 + (sims <= zo).sum()) / (B + 1), mean_es=e.mean(),
                                 realized_tail=d.r.values[tail].mean() if tail.any() else np.nan))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'portfolio_oos.csv'), index=False)


if __name__ == '__main__':
    main()
