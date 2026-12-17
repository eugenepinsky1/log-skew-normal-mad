"""Closed-form ES (Corollary 2(d)) of a univariate LSN fitted to the historical portfolio log-returns,
as a check on the simulated multivariate ES of Table 13."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from load import log_returns
from portfolio import SECTORS, fit_sn
from backtest import lsn_risk, ln_risk
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
P = json.load(open(os.path.join(RES, 'portfolio.json'))); out = {}
for h in ['monthly', 'quarterly', 'annual']:
    G = np.exp(log_returns(h)[SECTORS].values)
    for pf, w in [('minvar', np.array(P[h]['compare']['wv'])), ('equal', np.full(9, 1 / 9))]:
        y = np.log(G @ w); xi, om, a = fit_sn(y)
        out[f'{h}_{pf}'] = dict(lsn_univ=lsn_risk(xi, om, a, .05)[1], ln_univ=ln_risk(y.mean(), y.std(ddof=1), .05)[1], a=a)
        print(h, pf, {k: round(v, 4) for k, v in out[f'{h}_{pf}'].items()}, P[h][f'es_{pf}'])
json.dump(out, open(os.path.join(RES, 'portes_univariate.json'), 'w'), indent=1)
