"""Simulation check of the asymptotic SDs in qmad_asym.py, with a robust spread (IQR/1.349),
since a few replications reach the shape bound |a| = 50."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import qmad_fast as qf
from qmad_asym import asy_cov, fisher_ml, K, RES
from portfolio import fit_sn

rng = np.random.default_rng(3); w, a = 0.08, -2.5; d = a / np.sqrt(1 + a * a); rows = []
Vq, Vw, Vm = asy_cov(w, a), asy_cov(w, a, K), fisher_ml(w, a)
riqr = lambda v: (np.quantile(v, .75) - np.quantile(v, .25)) / 1.349
for n in [1410, 324]:
    est = []
    for r in range(500):
        zz = d * np.abs(rng.standard_normal(n)) + np.sqrt(1 - d * d) * rng.standard_normal(n)
        x = np.exp(w * zz)
        est.append([qf.fit(x)[2], qf.fit(x, K)[2], fit_sn(np.log(x), amax=50)[2], qf.fit(x)[1], qf.fit(x, K)[1]])
    E = np.array(est)
    for j, (lab, V, i) in enumerate([('Q-MAD a', Vq, 2), ('WQ-MAD a', Vw, 2), ('ML a', Vm, 2), ('Q-MAD w', Vq, 1), ('WQ-MAD w', Vw, 1)]):
        rows.append(dict(n=n, est=lab, median=np.median(E[:, j]), sim_robust_sd=riqr(E[:, j]), asy_sd=np.sqrt(V[i, i] / n),
                         at_bound=np.mean(np.abs(E[:, j]) > 49) if 'a' in lab[-1] else np.nan))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, 'qmad_asym_check.csv'), index=False)
