"""Q-MAD and WQ-MAD fits of the ETF returns with nonparametric bootstrap CIs for the shape
(B = 500, percentile), fitted w, and fitted versus sample MAD about the mean.
Usage: python3 qmad_boot.py [B]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import qmad_fast as qf
from load import TICKERS, log_returns
from portfolio import fit_sn
from lsn import lsn_moment

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
HS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['weekly', 'monthly', 'quarterly']
K = 1.5


def mad_mean_fit(xi, w, a):
    mu = lsn_moment(1, xi, w, a)
    return np.exp(xi) * qf.M(np.array([mu / np.exp(xi)]), w, a)[0]


rng = np.random.default_rng(17); rows = []
for h in HS:
    X = log_returns(h)
    for tk in TICKERS:
        y = X[tk].values; x = np.exp(y); n = len(x)
        fq = qf.fit(x); fw = qf.fit(x, K); fm = fit_sn(y, amax=50)
        bq, bw = [], []
        for _ in range(B):
            xb = x[rng.integers(0, n, n)]
            bq.append(qf.fit(xb)[2]); bw.append(qf.fit(xb, K)[2])
        bq, bw = np.array(bq), np.array(bw)
        mad_s = np.abs(x - x.mean()).mean()
        rows.append(dict(h=h, tk=tk, n=n, a_ml=fm[2], w_ml=fm[1], a_q=fq[2], w_q=fq[1], a_w=fw[2], w_w=fw[1],
                         q_lo=np.quantile(bq, .025), q_hi=np.quantile(bq, .975), q_negfrac=np.mean(bq < 0),
                         w_lo=np.quantile(bw, .025), w_hi=np.quantile(bw, .975), w_negfrac=np.mean(bw < 0),
                         mad_sample=mad_s, mad_fit_q=mad_mean_fit(*fq[:3]), mad_fit_w=mad_mean_fit(*fw[:3]),
                         mad_fit_ml=mad_mean_fit(*fm), sd_log=y.std()))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, 'qmad_boot.csv' if len(HS) == 3 else f'qmad_boot_{HS[0]}.csv'), index=False)
