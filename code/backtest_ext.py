"""Extensions of the VaR/ES backtest (Section 7.2).

(i)  Dependence-robust pooled tests: moving-block bootstrap over dates (all ten funds resampled
     together), for the exceedance rate, the Acerbi-Szekely Z2 and the LN-minus-LSN differences.
(ii) Christoffersen (1998) independence and conditional-coverage tests, fund by fund.
(iii) GARCH-filtered forecasts (monthly): GARCH(1,1) fitted to each 120-month window; normal or
     skew-normal innovations fitted to the standardized residuals; VaR/ES in closed form.
Usage: python3 backtest_ext.py [garch]   (the GARCH forecasts are computed only with 'garch' or if missing)
"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import chi2
from load import TICKERS
from backtest import ln_risk, lsn_risk, kupiec, z2, series, LEVELS
from portfolio import fit_sn

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
BLOCK = {'monthly': 12, 'quarterly': 4}


def block_boot(d, p, B, b, rng):
    """d: forecasts for the ten funds (columns t, tk, r, var_*, es_*). Dates resampled in moving blocks."""
    dates = np.sort(d.t.unique()); T = len(dates); idx = {t: i for i, t in enumerate(dates)}
    stats = {}
    for m in ['ln', 'lsn']:
        I = (d.r.values < d[f'var_{m}_{p}'].values).astype(float)
        zt = d.r.values * I / (p * np.abs(d[f'es_{m}_{p}'].values))
        stats[m] = (np.bincount(d.t.map(idx).values, I, T), np.bincount(d.t.map(idx).values, zt, T))
    cnt = np.bincount(d.t.map(idx).values, None, T)
    nb = int(np.ceil(T / b))
    def S(sel):
        N = cnt[sel].sum(); out = {}
        for m in ['ln', 'lsn']:
            out[m] = (stats[m][0][sel].sum() / N, 1 + stats[m][1][sel].sum() / N)
        return out
    obs = S(np.arange(T)); sims = []
    for _ in range(B):
        st = rng.integers(0, T - b + 1, nb)
        sel = (st[:, None] + np.arange(b)[None, :]).ravel()[:T]
        sims.append(S(sel))
    rows = []
    for m in ['ln', 'lsn']:
        rate, Z = obs[m]
        rs = np.array([s[m][0] for s in sims]); zs = np.array([s[m][1] for s in sims])
        binom_sd = np.sqrt(p * (1 - p) / cnt.sum())
        rows.append(dict(model=m, rate=rate, p_cov_block=np.mean(np.abs(rs - rate) >= abs(rate - p)),
                         design_effect=(rs.std() / binom_sd) ** 2, z2=Z, p_z2_block=np.mean(zs - Z <= Z)))
    dz = np.array([s['lsn'][1] - s['ln'][1] for s in sims]); D = obs['lsn'][1] - obs['ln'][1]
    de = np.array([abs(s['ln'][0] - p) - abs(s['lsn'][0] - p) for s in sims]); E = abs(obs['ln'][0] - p) - abs(obs['lsn'][0] - p)
    for r in rows:
        r.update(z2_diff=D, p_z2_diff=np.mean(dz - D >= D), cov_diff=E, p_cov_diff=np.mean(de - E >= E))
    return rows


def christoffersen(I, p):
    I = np.asarray(I, int); x = I.sum(); n = len(I)
    a = I[:-1]; c = I[1:]
    n00 = np.sum((a == 0) & (c == 0)); n01 = np.sum((a == 0) & (c == 1))
    n10 = np.sum((a == 1) & (c == 0)); n11 = np.sum((a == 1) & (c == 1))
    def ll(k, m, q):
        q = min(max(q, 1e-12), 1 - 1e-12); return (m - k) * np.log(1 - q) + k * np.log(q)
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p1 = (n01 + n11) / (n - 1)
    lr_ind = -2 * (ll(n01 + n11, n - 1, p1) - ll(n01, n00 + n01, p01) - ll(n11, n10 + n11, p11))
    lr_uc = chi2.isf(kupiec(x, n, p), 1)
    return chi2.sf(lr_ind, 1), chi2.sf(lr_uc + lr_ind, 2)


def garch_forecasts():
    from arch import arch_model
    warnings.filterwarnings('ignore')
    recs = []
    L, win = series()['monthly']
    for tk in TICKERS + ['EW']:
        y = L[tk].values
        for t in range(win, len(y)):
            yw = 100 * y[t - win:t]
            try:
                res = arch_model(yw, mean='Constant', vol='GARCH', p=1, q=1, dist='normal').fit(disp='off')
                mu = res.params['mu'] / 100; sig = np.sqrt(res.forecast(horizon=1).variance.values[-1, 0]) / 100
                e = res.std_resid; ok = np.isfinite(sig) and res.convergence_flag == 0
            except Exception:
                ok = False
            if not ok:
                mu, sig = yw.mean() / 100, yw.std(ddof=1) / 100; e = (yw - yw.mean()) / yw.std(ddof=1)
            e = e[np.isfinite(e)]; e = (e - e.mean()) / e.std()
            xe, we, ae = fit_sn(e)
            rec = dict(h='monthly', tk=tk, t=t, r=np.exp(y[t]) - 1, ok=ok, sig=sig, a=ae)
            for p in LEVELS:
                rec[f'var_ln_{p}'], rec[f'es_ln_{p}'] = ln_risk(mu, sig, p)
                rec[f'var_lsn_{p}'], rec[f'es_lsn_{p}'] = lsn_risk(mu + sig * xe, sig * we, ae, p)
            recs.append(rec)
        print('garch', tk, flush=True)
    df = pd.DataFrame(recs); df.to_csv(os.path.join(RES, 'backtest_garch_forecasts.csv'), index=False)
    return df


def evaluate(df, label, rng, B=10000):
    rows = []
    for h in df.h.unique():
        for p in LEVELS:
            d = df[(df.h == h) & df.tk.isin(TICKERS)]
            for r in block_boot(d, p, B, BLOCK[h], rng):
                m = r['model']; dd = d
                pc = [christoffersen((lambda q: q.r.values < q[f'var_{m}_{p}'].values)(g.sort_values('t')), p) for _, g in dd.groupby('tk')]
                e = df[(df.h == h) & (df.tk == 'EW')].sort_values('t')
                pe = christoffersen(e.r.values < e[f'var_{m}_{p}'].values, p)
                r.update(set=label, h=h, p=p, n=len(d), ind_rej=sum(q[0] < .05 for q in pc), cc_rej=sum(q[1] < .05 for q in pc),
                         ew_p_ind=pe[0], ew_p_cc=pe[1])
                if label == 'garch':
                    x = int((e.r < e[f'var_{m}_{p}']).sum()); r.update(ew_rate=x / len(e), ew_kupiec=kupiec(x, len(e), p),
                                                                        ew_z2=z2(e.r.values, e[f'var_{m}_{p}'].values, e[f'es_{m}_{p}'].values, p),
                                                                        pooled_kupiec=kupiec(int(round(r['rate'] * len(d))), len(d), p))
                rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return rows


if __name__ == '__main__':
    rng = np.random.default_rng(2024)
    base = pd.read_csv(os.path.join(RES, 'backtest_forecasts.csv'))
    rows = evaluate(base, 'unconditional', rng)
    gpath = os.path.join(RES, 'backtest_garch_forecasts.csv')
    g = garch_forecasts() if ('garch' in sys.argv or not os.path.exists(gpath)) else pd.read_csv(gpath)
    rows += evaluate(g, 'garch', rng)
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'backtest_ext.csv'), index=False)
