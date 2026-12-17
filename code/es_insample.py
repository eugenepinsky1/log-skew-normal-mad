"""In-sample 5% expected shortfall of simple returns: empirical, log-normal fit and log-skew-normal fit."""
import os
import numpy as np, pandas as pd
from load import log_returns, TICKERS
from portfolio import fit_sn, SECTORS
from backtest import ln_risk, lsn_risk

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for h in ['monthly', 'quarterly', 'annual']:
    L = log_returns(h)
    L['EW'] = np.log(np.exp(L[SECTORS]).mean(axis=1))
    for tk in TICKERS + ['EW']:
        y = L[tk].values; r = np.sort(np.exp(y) - 1)
        k = int(np.ceil(0.05 * len(r)))
        xi, w, a = fit_sn(y)
        rows.append(dict(h=h, tk=tk, n=len(y), emp=r[:k].mean(), ln=ln_risk(y.mean(), y.std(ddof=1), 0.05)[1],
                         lsn=lsn_risk(xi, w, a, 0.05)[1]))
d = pd.DataFrame(rows); d.to_csv(os.path.join(HERE, '..', 'results', 'es_insample.csv'), index=False)
for h in ['monthly', 'quarterly', 'annual']:
    s = d[d.h == h]
    print(h, 'median ES emp %.3f ln %.3f lsn %.3f' % (s.emp.median(), s.ln.median(), s.lsn.median()),
          'ln/emp %.3f lsn/emp %.3f' % ((s.ln / s.emp).median(), (s.lsn / s.emp).median()),
          'lsn closer in', int((abs(s.lsn - s.emp) < abs(s.ln - s.emp)).sum()), 'of', len(s))
