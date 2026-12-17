"""Fit SN and skew-t to ETF log returns by horizon; test log-normality (a = 0).

Usage: python3 fit_horizons.py [B]   (B = bootstrap replicates, default 300; the paper should use >= 2000).
The bootstrap is skipped for n >= 2000 (daily), where it is slow and the chi-square p-values are
already tiny. The LR statistic is pivotal under normality, so one null sample of size B per horizon
is shared by all funds.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from load import TICKERS, RULES, log_returns
from fitting import standardize, lr_sn, lr_st, null_lr
from lsn import lognormal_simple_skew

B = int(sys.argv[1]) if len(sys.argv) > 1 else 300
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'lsn_results.csv')
rng = np.random.default_rng(7)
rows = []
NULL = {}
for h in RULES:
    X = log_returns(h)
    n0 = len(X)
    if n0 < 2000:     # LR is pivotal under normality (z is standardized): one null sample per n
        NULL[h] = null_lr(n0, B, rng)
        np.save(os.path.join(os.path.dirname(OUT), f'null_lr_{h}.npy'), NULL[h])
    for t in TICKERS:
        x = X[t].values; n = len(x); z = standardize(x)
        lr1, a_sn = lr_sn(z)
        lr2, a_st, nu = lr_st(z)
        rows.append(dict(h=h, tk=t, n=n, skew_log=stats.skew(x), skew_simple=stats.skew(np.exp(x) - 1),
                         lognormal_implied_skew=lognormal_simple_skew(x.std()), exkurt_log=stats.kurtosis(x),
                         a_sn=a_sn, p_sn_chi2=stats.chi2.sf(lr1, 1),
                         p_sn_boot=(1 + np.sum(NULL[h] >= lr1)) / (B + 1) if h in NULL else np.nan,
                         a_st=a_st, nu_st=nu, p_skewt_vs_t=stats.chi2.sf(lr2, 1)))
        print(h, t, n, f"skew={rows[-1]['skew_log']:.3f}  p_chi2={rows[-1]['p_sn_chi2']:.3g}"
              f"  p_boot={rows[-1]['p_sn_boot']:.3g}  p_st={rows[-1]['p_skewt_vs_t']:.3g}", flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
