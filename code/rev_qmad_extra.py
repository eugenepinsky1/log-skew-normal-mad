"""Revision: sensitivity of the Q-MAD/WQ-MAD point estimates to the shape bound, the parametrization and
the winsorizing constant k; optimizer diagnostics; Jacobian conditioning; asymptotic efficiency by k.
Writes CSV files into the folder given as the first argument."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import qmad_fast as qf
import rev_qmad as rq
from load import TICKERS, log_returns
import qmad_asym as qa

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
HS = ['weekly', 'monthly', 'quarterly']

# 0. consistency: theta-parametrized fit with |alpha| <= 50 versus the original fit
X = log_returns('monthly')
for tk in ['XLB', 'XLU', 'XLY']:
    x = np.exp(X[tk].values)
    print('check', tk, np.round(qf.fit(x)[:3], 4), np.round(rq.fit_th(x, amax=50)[:3], 4), flush=True)

# 1. bound / parametrization / k sensitivity of point estimates, optimizer diagnostics
rows = []
for h in HS:
    X = log_returns(h)
    for tk in TICKERS:
        x = np.exp(X[tk].values)
        r = dict(h=h, tk=tk, n=len(x))
        for est, k in [('q', None), ('w', 1.5)]:
            for A in [20, 50, 200, None]:
                f = rq.fit_th(x, k, A)
                lab = 'inf' if A is None else str(A)
                r[f'{est}_a_{lab}'] = f[2]; r[f'{est}_d_{lab}'] = np.sin(f[4]); r[f'{est}_cost_{lab}'] = f[3]
            # optimizer diagnostics for the baseline (|alpha| <= 50)
            f, allr = rq.fit_th(x, k, 50, return_all=True)
            costs = np.array([rr.cost for rr in allr])
            r[f'{est}_starts_same'] = int(np.sum(np.abs([rr.x[1] for rr in allr] - np.arctan(f[2])) < 1e-4))
            r[f'{est}_nfev_max'] = int(max(rr.nfev for rr in allr))
            r[f'{est}_status'] = ','.join(str(rr.status) for rr in allr)
            r[f'{est}_rescost'] = f[3]
            J = rq.jac(f[1], f[4], k, 'alpha'); Jt = rq.jac(f[1], f[4], k, 'theta')
            r[f'{est}_sv_alpha'] = np.linalg.svd(J, compute_uv=False)[-1]
            r[f'{est}_sv_theta'] = np.linalg.svd(Jt, compute_uv=False)[-1]
        for k in [1.0, 2.0, 3.0]:
            f = rq.fit_th(x, k, 50)
            r[f'w{k:g}_a'] = f[2]; r[f'w{k:g}_w'] = f[1]
        prof = rq.profile_cost(x, [-2, -5, -10, -50, -np.inf])
        for a_, c_ in zip(['-2', '-5', '-10', '-50', '-inf'], prof):
            r[f'prof_{a_}'] = c_
        rows.append(r)
        print({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items()
               if k_ in ('h', 'tk', 'q_a_20', 'q_a_50', 'q_a_200', 'q_a_inf', 'w_a_inf', 'q_sv_alpha', 'q_sv_theta',
                         'q_starts_same', 'w1_a', 'w2_a', 'w3_a')}, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'rev_qmad_sensitivity.csv'), index=False)

# 2. Jacobian conditioning over a broad grid, alpha versus theta parametrization (Q-MAD)
rows = []
for w in [0.02, 0.05, 0.1, 0.3, 1.0, 2.0, 3.0]:
    for a in [-1000, -200, -50, -20, -8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8, 20, 50, 200, 1000]:
        th = np.arctan(a)
        sa = np.linalg.svd(rq.jac(w, th, None, 'alpha'), compute_uv=False)
        st = np.linalg.svd(rq.jac(w, th, None, 'theta'), compute_uv=False)
        rows.append(dict(w=w, a=a, sv_min_alpha=sa[-1], cond_alpha=sa[0] / sa[-1],
                         sv_min_theta=st[-1], cond_theta=st[0] / st[-1]))
    for th, lab in [(rq.TH_EDGE, 'inf'), (-rq.TH_EDGE, '-inf')]:
        st = np.linalg.svd(rq.jac(w, th, None, 'theta'), compute_uv=False)
        rows.append(dict(w=w, a=lab, sv_min_alpha=np.nan, cond_alpha=np.nan, sv_min_theta=st[-1], cond_theta=st[0] / st[-1]))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'rev_jacobian_grid.csv'), index=False)
print(pd.DataFrame(rows).round(6).to_string(), flush=True)

# 3. asymptotic efficiency of WQ-MAD by k (w = 0.08)
rows = []
for a in [-1.0, -2.5, -5.0]:
    Vml = qa.fisher_ml(0.08, a)
    for k in [None, 1.0, 1.5, 2.0, 3.0]:
        V = qa.asy_cov(0.08, a, k, N=2_000_000, seed=1)
        rows.append(dict(a=a, k='none' if k is None else k,
                         eff_xi=Vml[0, 0] / V[0, 0], eff_w=Vml[1, 1] / V[1, 1], eff_a=Vml[2, 2] / V[2, 2]))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'rev_eff_by_k.csv'), index=False)
