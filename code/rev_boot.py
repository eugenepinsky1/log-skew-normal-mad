"""Revision: bootstrap of the Q-MAD and WQ-MAD shape estimates with boundary diagnostics.

Usage: python3 rev_boot.py MODE B SEED OUT   (MODE = iid or block)
iid  : resample returns independently (as in the first submission).
block: moving-block bootstrap with block length ceil(n^(1/3)) (Kunsch 1989; Hall, Horowitz and Jing 1995),
       which keeps serial dependence and volatility clustering within blocks.
For every fund and horizon it records the point estimates, percentile intervals for alpha and for
delta = alpha / sqrt(1 + alpha^2), the share of bootstrap estimates at the bound |alpha| = 50 and the
share of negative estimates. All bootstrap draws are saved to OUT.npz.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import qmad_fast as qf
from load import TICKERS, log_returns

K = 1.5
HS = ['weekly', 'monthly', 'quarterly']
AT_BOUND = qf.AMAX - 1e-3


def block_indices(n, ell, rng):
    nb = int(np.ceil(n / ell))
    starts = rng.integers(0, n - ell + 1, nb)
    return (starts[:, None] + np.arange(ell)[None, :]).ravel()[:n]


def run(mode, B, seed, out):
    rng = np.random.default_rng(seed)
    rows, draws = [], {}
    for h in HS:
        X = log_returns(h)
        for tk in TICKERS:
            x = np.exp(X[tk].values); n = len(x); ell = int(np.ceil(n ** (1 / 3)))
            fq, fw = qf.fit(x), qf.fit(x, K)
            bq, bw = np.empty(B), np.empty(B)
            for b in range(B):
                idx = rng.integers(0, n, n) if mode == 'iid' else block_indices(n, ell, rng)
                bq[b] = qf.fit(x[idx])[2]; bw[b] = qf.fit(x[idx], K)[2]
            draws[f'{h}_{tk}_q'] = bq; draws[f'{h}_{tk}_w'] = bw
            d = lambda a: a / np.sqrt(1 + a * a)
            r = dict(h=h, tk=tk, n=n, block=ell if mode == 'block' else 1,
                     a_q=fq[2], a_w=fw[2], w_q=fq[1], w_w=fw[1],
                     q_lo=np.quantile(bq, .025), q_hi=np.quantile(bq, .975),
                     w_lo=np.quantile(bw, .025), w_hi=np.quantile(bw, .975),
                     dq_lo=np.quantile(d(bq), .025), dq_hi=np.quantile(d(bq), .975),
                     dw_lo=np.quantile(d(bw), .025), dw_hi=np.quantile(d(bw), .975),
                     q_bound=np.mean(np.abs(bq) >= AT_BOUND), w_bound=np.mean(np.abs(bw) >= AT_BOUND),
                     q_neg=np.mean(bq < 0), w_neg=np.mean(bw < 0))
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            pd.DataFrame(rows).to_csv(out + '.csv', index=False)
            np.savez(out + '.npz', **draws)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
