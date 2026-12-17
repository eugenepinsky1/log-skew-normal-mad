"""MAD- versus variance-optimal portfolios of sector ETFs under multivariate log-skew-normal returns.

Log-returns Y = xi + w * Z, with Z multivariate skew-normal: Z = delta |U0| + V, V ~ N(0, Psi),
Psi = Obar - delta delta^T, Obar a correlation matrix. Marginals: Z_i ~ SN(alpha_i).
Calibration per horizon: marginal ML fits (xi_i, w_i, alpha_i) on log-returns, and Obar chosen
so that corr(Z) equals the sample correlation of log-returns.
"""
import sys, json, os
import numpy as np, pandas as pd
from scipy import optimize
from scipy.stats import norm
from load import log_returns
from fitting import nll_sn

SECTORS = ['XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLU', 'XLV', 'XLY']
CAP = 1.0   # long-only; set to 0.30 for a 30% weight cap
HERE = os.path.dirname(os.path.abspath(__file__))


def fit_sn(y, amax=20.0):
    starts = [[y.mean(), np.log(y.std()), a] for a in (-3, -1, 0, 1)]
    r = min((optimize.minimize(nll_sn, s, args=(y,), method='L-BFGS-B',
                               bounds=[(None, None), (None, None), (-amax, amax)]) for s in starts),
            key=lambda r: r.fun)
    return r.x[0], np.exp(r.x[1]), r.x[2]


def calibrate(Y):
    """Return xi, w, alpha, delta, Obar (and the shrink factor applied to delta, if any)."""
    pars = np.array([fit_sn(Y[:, i]) for i in range(Y.shape[1])])
    xi, w, al = pars.T
    d = al / np.sqrt(1 + al ** 2)
    R = np.corrcoef(Y, rowvar=False)
    shrink = 1.0
    for _ in range(60):
        dd = shrink * d
        v = 1 - 2 * dd ** 2 / np.pi
        Ob = R * np.sqrt(np.outer(v, v)) + 2 / np.pi * np.outer(dd, dd)
        np.fill_diagonal(Ob, 1.0)
        Psi = Ob - np.outer(dd, dd)
        if np.linalg.eigvalsh(Psi).min() > 1e-8:
            break
        shrink *= 0.97
    dd = shrink * d
    al_used = dd / np.sqrt(1 - dd ** 2)
    return xi, w, al_used, dd, Ob, shrink


def simulate(xi, w, dd, Ob, S, rng, wscale=1.0):
    Psi = Ob - np.outer(dd, dd)
    L = np.linalg.cholesky(Psi + 1e-12 * np.eye(len(dd)))
    U0 = np.abs(rng.standard_normal(S))
    Z = U0[:, None] * dd[None, :] + rng.standard_normal((S, len(dd))) @ L.T
    return np.exp(xi[None, :] + wscale * w[None, :] * Z)          # gross returns


def exact_cov(xi, w, dd, Ob, wscale=1.0):
    """Cov of gross returns from the MSN moment generating function M(t)=2 exp(t'Ob t/2) Phi(delta't)."""
    k = len(xi); ws = wscale * w
    M = lambda t: 2 * np.exp(0.5 * t @ Ob @ t) * norm.cdf(dd @ t)
    E = np.array([np.exp(xi[i]) * M(ws[i] * np.eye(k)[i]) for i in range(k)])
    C = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            t = ws[i] * np.eye(k)[i] + ws[j] * np.eye(k)[j]
            C[i, j] = np.exp(xi[i] + xi[j]) * M(t) - E[i] * E[j]
    return E, C


def min_var(C):
    k = len(C)
    cons = [{'type': 'eq', 'fun': lambda x: x.sum() - 1}]
    r = optimize.minimize(lambda x: x @ C @ x, np.full(k, 1 / k), jac=lambda x: 2 * C @ x,
                          bounds=[(0, CAP)] * k, constraints=cons, method='SLSQP',
                          options=dict(ftol=1e-15, maxiter=500))
    return r.x


def min_mad(X):
    """Konno-Yamazaki LP: minimize mean |(X - mean X) w| subject to budget and caps."""
    S, k = X.shape
    D = X - X.mean(0)
    c = np.concatenate([np.zeros(k), np.full(S, 1.0 / S)])
    from scipy.sparse import csr_matrix, hstack, vstack, identity
    Ds = csr_matrix(D); I = identity(S, format='csr')
    A = vstack([hstack([Ds, -I]), hstack([-Ds, -I])]).tocsr()
    b = np.zeros(2 * S)
    Aeq = csr_matrix(np.concatenate([np.ones(k), np.zeros(S)])[None, :])
    r = optimize.linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[1.0],
                         bounds=[(0, CAP)] * k + [(0, None)] * S, method='highs')
    return r.x[:k]


def risk(X, wt):
    p = X @ wt
    return np.mean(np.abs(p - p.mean())), p.std()


def compare(xi, w, dd, Ob, rng, wscale=1.0, S_opt=40000, S_eval=1_000_000):
    E, C = exact_cov(xi, w, dd, Ob, wscale)
    wv = min_var(C)
    Xo = simulate(xi, w, dd, Ob, S_opt, rng, wscale)
    wm = min_mad(Xo)
    Xe = simulate(xi, w, dd, Ob, S_eval, rng, wscale)
    madv, sdv = risk(Xe, wv); madm, sdm = risk(Xe, wm)
    return dict(gap_mad=100 * (madv / madm - 1), gap_sd=100 * (sdm / sdv - 1),
                ratio_v=madv / sdv, ratio_m=madm / sdm, turnover=0.5 * np.abs(wv - wm).sum(),
                wv=wv.round(4).tolist(), wm=wm.round(4).tolist(), port_vol=sdv)


def historical(Xh):
    """In-sample historical scenario portfolios."""
    wv = min_var(np.cov(Xh, rowvar=False))
    wm = min_mad(Xh)
    madv, sdv = risk(Xh, wv); madm, sdm = risk(Xh, wm)
    return dict(gap_mad=100 * (madv / madm - 1), gap_sd=100 * (sdm / sdv - 1), turnover=0.5 * np.abs(wv - wm).sum())


def es(p, q=0.05):
    """Expected shortfall of simple returns: mean of the worst 100q% (negative number)."""
    p = np.sort(p - 1.0)
    return p[:max(1, int(np.ceil(q * len(p))))].mean()


def sim_lognormal(Y, S, rng):
    m, C = Y.mean(0), np.cov(Y, rowvar=False)
    return np.exp(rng.multivariate_normal(m, C, size=S))


if __name__ == '__main__':
    rng = np.random.default_rng(2026)
    out = {}
    for h in ['monthly', 'quarterly', 'annual']:
        Y = log_returns(h)[SECTORS].values
        xi, w, al, dd, Ob, shrink = calibrate(Y)
        cmp_ = compare(xi, w, dd, Ob, rng)
        wv = np.array(cmp_['wv'])
        Xm = simulate(xi, w, dd, Ob, 1_000_000, rng); Xl = sim_lognormal(Y, 1_000_000, rng)
        res = dict(n=len(Y), alpha=al.round(3).tolist(), omega=w.round(4).tolist(), shrink=shrink, compare=cmp_,
                   historical=historical(np.exp(Y)),
                   es_minvar=dict(lsn=es(Xm @ wv), lognormal=es(Xl @ wv), empirical=es(np.exp(Y) @ wv)),
                   es_equal=dict(lsn=es(Xm.mean(1)), lognormal=es(Xl.mean(1)), empirical=es(np.exp(Y).mean(1))))
        out[h] = res
        print(h, {k: res[k] for k in ('n', 'shrink', 'es_minvar', 'es_equal')},
              {kk: round(vv, 4) for kk, vv in cmp_.items() if isinstance(vv, float)}, res['historical'], flush=True)
    Y = log_returns('quarterly')[SECTORS].values
    xi, w, al, dd, Ob, shrink = calibrate(Y)
    out['scaling'] = {}
    for k in [1.0, 1.5, 2.0, 3.0, 4.0]:
        r = compare(xi, w, dd, Ob, rng, wscale=k)
        out['scaling'][str(k)] = r
        print('scale', k, {kk: round(vv, 4) for kk, vv in r.items() if isinstance(vv, float)}, flush=True)
    json.dump(out, open(os.path.join(HERE, '..', 'results', 'portfolio.json'), 'w'), indent=1, default=float)
