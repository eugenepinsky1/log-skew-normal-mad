"""Revision: smallest singular value of the Q-MAD Jacobian in the (log w, delta) parametrization,
including the half-normal limits delta = +-1. Writes rev_jacobian_delta.csv to the folder given as argument."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev_qmad as rq

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'


def jac_delta(w, d, k=None, e=1e-6):
    f = lambda lw, dd: np.log(rq.B_th(np.exp(lw), np.arcsin(np.clip(dd, -1, 1)), k))
    lw = np.log(w)
    c1 = (f(lw + e, d) - f(lw - e, d)) / (2 * e)
    h = 1e-5
    if d + h > 1:
        c2 = (f(lw, d) - f(lw, d - 2 * h)) / (2 * h)
    elif d - h < -1:
        c2 = (f(lw, d + 2 * h) - f(lw, d)) / (2 * h)
    else:
        c2 = (f(lw, d + h) - f(lw, d - h)) / (2 * h)
    return np.column_stack([c1, c2])


rows = []
for w in [0.02, 0.05, 0.1, 0.3, 1.0, 2.0, 3.0]:
    for a in [-np.inf, -1000, -50, -8, -2, -0.5, 0.5, 2, 8, 50, 1000, np.inf]:
        d = np.sign(a) if np.isinf(a) else a / np.sqrt(1 + a * a)
        d = np.clip(d, -np.sin(rq.TH_EDGE), np.sin(rq.TH_EDGE))
        sv = np.linalg.svd(jac_delta(w, d), compute_uv=False)
        rows.append(dict(w=w, a=a, delta=d, sv_min_delta=sv[-1], cond_delta=sv[0] / sv[-1]))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'rev_jacobian_delta.csv'), index=False)
