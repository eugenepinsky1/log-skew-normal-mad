"""Robustness: repeat the a = 0 test with the crisis years 2008 and 2020 removed."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from load import TICKERS, log_returns
from fitting import standardize, lr_sn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'robust_excl_2008_2020.csv')
rows = []
for h in ['monthly', 'quarterly']:
    X = log_returns(h, exclude_years=(2008, 2020))
    for t in TICKERS:
        x = X[t].values; lr, a = lr_sn(standardize(x))
        rows.append(dict(h=h, tk=t, n=len(x), skew_log=stats.skew(x), a_sn=a, p_sn_chi2=stats.chi2.sf(lr, 1)))
df = pd.DataFrame(rows)
print(df.groupby('h').agg(n=('n', 'first'), median_skew=('skew_log', 'median'),
                          negative=('skew_log', lambda s: (s < 0).sum()),
                          rejected_5pct=('p_sn_chi2', lambda p: (p < .05).sum())))
df.to_csv(OUT, index=False)
