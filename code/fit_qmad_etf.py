"""Original-scale quartile-MAD fits of the LSN model to ETF gross returns, compared with ML."""
import sys, time
import numpy as np, pandas as pd
from load import log_returns, TICKERS
from fitting import lr_sn, standardize
from qmad_lsn import fit_qmad

rows = []
for h in ['weekly', 'monthly', 'quarterly']:
    for excl in [(), (2008, 2020)]:
        X = log_returns(h, exclude_years=excl)
        for tk in TICKERS:
            y = X[tk].values
            _, a_ml = lr_sn(standardize(y))   # standardize: the starting values and bounds of lr_sn assume z-scores
            t = time.time()
            xi, w, a_q, cost = fit_qmad(np.exp(y))
            rows.append(dict(h=h, excl=bool(excl), tk=tk, n=len(y), a_ml=a_ml, a_qmad=a_q, w_qmad=w, xi_qmad=xi,
                             cost=cost, secs=time.time() - t))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('../results/qmad_lsn.csv', index=False)
