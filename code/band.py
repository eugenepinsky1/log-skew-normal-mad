"""Range of MAD/SD of the log-skew-normal over the shape a, as a function of log-volatility w."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from lsn import lsn_ratio, sn_ratio

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'band.csv')
A = np.concatenate([-np.logspace(2.5, -2, 120), [0.0], np.logspace(-2, 2.5, 120)])
W = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
rows = []
for w in W:
    r = np.array([lsn_ratio(w, a) for a in A])
    rows.append(dict(w=w, ratio_min=r.min(), a_at_min=A[r.argmin()], ratio_max=r.max(), a_at_max=A[r.argmax()],
                     ratio_lognormal=lsn_ratio(w, 0.0), width_pct=100 * (r.max() / r.min() - 1)))
df = pd.DataFrame(rows)
sn = np.array([sn_ratio(a) for a in A])
print(f'SN band for reference: {sn.min():.5f} - {sn.max():.5f}')
print(df.round(5).to_string(index=False))
df.to_csv(OUT, index=False)
