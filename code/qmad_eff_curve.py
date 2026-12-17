"""Asymptotic efficiency of Q-MAD and WQ-MAD relative to ML as a function of the shape (w = 0.08)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from qmad_asym import asy_cov, fisher_ml, K, RES
rows = []
for a in [-8, -6, -5, -4, -3, -2.5, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]:
    Vm = fisher_ml(0.08, a); Vq = asy_cov(0.08, a, N=2_000_000); Vw = asy_cov(0.08, a, K, N=2_000_000)
    for i, par in enumerate(['xi', 'w', 'a']):
        rows.append(dict(a=a, par=par, eff_q=Vm[i, i] / Vq[i, i], eff_w=Vm[i, i] / Vw[i, i]))
    print(a, [round(r['eff_w'], 3) for r in rows[-3:]], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, 'qmad_eff_curve.csv'), index=False)
