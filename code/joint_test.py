"""Joint test of log-normality across the ten funds, preserving their cross-correlation.

Null: log-returns of the ten funds are jointly normal (all prices log-normal) with the sample
mean and covariance. Statistics: S = sum of the ten LR statistics, and the number of funds whose
chi2(1) p-value is below 5%. Each replication simulates all ten funds on the same dates.
Usage: python3 joint_test.py [B]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from load import TICKERS, log_returns
from fitting import standardize, lr_sn

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
crit = stats.chi2.ppf(0.95, 1)
rng = np.random.default_rng(11)
rows = []
for h in ['weekly', 'monthly', 'quarterly', 'annual']:
    X = log_returns(h)[TICKERS].values
    n = len(X)
    lr = np.array([lr_sn(standardize(X[:, j]))[0] for j in range(10)])
    S, K = lr.sum(), (lr > crit).sum()
    C = np.corrcoef(X, rowvar=False); L = np.linalg.cholesky(C)
    Bh = B if n < 1000 else max(200, B // 4)
    sims = []
    for b in range(Bh):
        Y = rng.standard_normal((n, 10)) @ L.T
        l = np.array([lr_sn(standardize(Y[:, j]))[0] for j in range(10)])
        sims.append((l.sum(), (l > crit).sum(), l.max()))
    sims = np.array(sims)
    rows.append(dict(h=h, n=n, B=Bh, S=S, p_S=(1 + (sims[:, 0] >= S).sum()) / (Bh + 1),
                     K=K, p_K=(1 + (sims[:, 1] >= K).sum()) / (Bh + 1),
                     null_mean_K=sims[:, 1].mean(), null_q95_K=np.quantile(sims[:, 1], .95),
                     null_q95_S=np.quantile(sims[:, 0], .95), avg_corr=C[np.triu_indices(10, 1)].mean()))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, 'joint_test.csv'), index=False)
