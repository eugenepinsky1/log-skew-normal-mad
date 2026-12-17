"""Compare all VaR/ES forecasting models on identical forecast sets.

Per model (pooled over funds/industries): exceedance rate, block-bootstrap coverage p-value, Z2 and its
block p-value, and the mean FZ0 loss of Patton, Ziegel and Chen (2019), a strictly consistent scoring
function for (VaR, ES) jointly:  L = -1{r<=v}(v-r)/(p e) + v/e + log(-e) - 1  (e < v < 0).
The FZ0 differences against the LSN are tested with the same moving-block bootstrap over dates.
Usage: python3 bench_eval.py etf|ff5
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from load import TICKERS
from backtest import LEVELS

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
BLOCK = {'monthly': 12, 'quarterly': 4}
NAMES = {'ln': 'LN', 'lsn': 'LSN', 'hs': 'HS', 'cf': 'CF', 'st': 'ST', 'gn': 'GARCH-N', 'gsn': 'GARCH-SN', 'gst': 'GARCH-ST'}


def load(u):
    if u == 'etf':
        a = pd.read_csv(os.path.join(RES, 'backtest_forecasts.csv')); a = a[a.tk.isin(TICKERS)]
        g = pd.read_csv(os.path.join(RES, 'backtest_garch_forecasts.csv')); g = g[g.tk.isin(TICKERS)]
        g = g.rename(columns={c: c.replace('_ln_', '_gn_').replace('_lsn_', '_gsn_') for c in g.columns})
        b = pd.read_csv(os.path.join(RES, 'bench_etf_forecasts.csv')); b = b[b.tk.isin(TICKERS)]
        keep = ['h', 'tk', 't'] + [c for c in g.columns if c.startswith(('var_', 'es_'))]
        d = a.merge(b.drop(columns='r'), on=['h', 'tk', 't']).merge(g[keep], on=['h', 'tk', 't'], how='left')
    else:
        a = pd.read_csv(os.path.join(RES, 'ff5_backtest_forecasts.csv'))
        b = pd.read_csv(os.path.join(RES, 'bench_ff5_forecasts.csv'))
        d = a.merge(b.drop(columns='r'), on=['h', 'tk', 't'])
    return d


def fz0(r, v, e, p):
    return -((r <= v) * (v - r)) / (p * e) + v / e + np.log(-e) - 1


def evaluate(d, h, p, B=10000, seed=1):
    models = [m for m in NAMES if f'var_{m}_{p}' in d and d[f'var_{m}_{p}'].notna().any()]
    cols = [f'{k}_{m}_{p}' for m in models for k in ('var', 'es')]
    ok = d[cols].notna().all(axis=1)
    for m in models:
        ok &= (d[f'es_{m}_{p}'] < d[f'var_{m}_{p}']) & (d[f'var_{m}_{p}'] < 0)
    d = d[ok]
    dates = np.sort(d.t.unique()); T = len(dates); ix = d.t.map({t: i for i, t in enumerate(dates)}).values
    cnt = np.bincount(ix, None, T); r = d.r.values
    S = {}
    for m in models:
        v, e = d[f'var_{m}_{p}'].values, d[f'es_{m}_{p}'].values; I = (r < v).astype(float)
        S[m] = (np.bincount(ix, I, T), np.bincount(ix, r * I / (p * np.abs(e)), T), np.bincount(ix, fz0(r, v, e, p), T))
    rng = np.random.default_rng(seed); b = BLOCK[h]; nb = int(np.ceil(T / b))
    sels = [(st[:, None] + np.arange(b)[None, :]).ravel()[:T] for st in (rng.integers(0, T - b + 1, nb) for _ in range(B))]
    def stat(m, sel):
        N = cnt[sel].sum(); return S[m][0][sel].sum() / N, 1 + S[m][1][sel].sum() / N, S[m][2][sel].sum() / N
    full = np.arange(T); obs = {m: stat(m, full) for m in models}
    boot = {m: np.array([stat(m, s) for s in sels]) for m in models}
    rows = []
    for m in models:
        rate, z, L = obs[m]; bb = boot[m]
        dL = L - obs['lsn'][2]; dLb = bb[:, 2] - boot['lsn'][:, 2]
        rows.append(dict(h=h, p=p, model=NAMES[m], n=len(d), rate=rate,
                         p_cov=np.mean(np.abs(bb[:, 0] - rate) >= abs(rate - p)),
                         z2=z, p_z2=np.mean(bb[:, 1] - z <= z), fz0=L, d_fz0=dL,
                         p_vs_lsn=np.nan if m == 'lsn' else np.mean(np.abs(dLb - dL) >= abs(dL))))
    return rows


if __name__ == '__main__':
    u = sys.argv[1]; d = load(u); rows = []
    for h in ['monthly', 'quarterly']:
        for p in LEVELS:
            rows += evaluate(d[d.h == h], h, p)
            print(pd.DataFrame(rows[-8:]).round(4).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f'bench_{u}_eval.csv'), index=False)
