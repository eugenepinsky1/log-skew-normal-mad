"""Revision: Monte Carlo replications, convergence in the number of scenarios, r(w) diagnostics (constants of
Proposition 3) and calibration sensitivity for the MAD- versus variance-optimal comparison.
This is the code that produced results/rev_portfolio_replications.csv, rev_rw_diagnostics.csv,
rev_portfolio_convergence.csv, rev_calibration_marginals.csv and rev_calibration_sensitivity.csv.
Usage: python3 rev_run_portfolio_checks.py OUTDIR   (about 1-2 hours on two cores)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import portfolio as pf
import rev_portfolio as rp
import lsn
from load import log_returns
from fitting import nll_sn

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
SECT = pf.SECTORS
cals = {h: pf.calibrate(log_returns(h)[SECT].values) for h in ['monthly', 'quarterly', 'annual']}


def sn_skew(a):
    m = np.sqrt(2 / np.pi) * a / np.sqrt(1 + a * a)
    return (4 - np.pi) / 2 * m ** 3 / (1 - m * m) ** 1.5


# (1) 20 replications per configuration
rng = np.random.default_rng(20261216)
rows = []
for h, s in [(h, 1.0) for h in ['monthly', 'quarterly', 'annual']] + [('quarterly', s) for s in [1.5, 2.0, 3.0, 4.0]]:
    wv, out = rp.replicate(cals[h], 20, rng, wscale=s)
    rows += [dict(h=h, scale=s, rep=i, **o) for i, o in enumerate(out)]
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'rev_portfolio_replications.csv'), index=False)

# (2) variation of r(w) and the constants of Proposition 3
rng = np.random.default_rng(7)
diag = []
for h, s in [('monthly', 1.0), ('quarterly', 1.0), ('annual', 1.0), ('quarterly', 4.0)]:
    xi, w, al, dd, Ob, _ = cals[h]
    E, C = pf.exact_cov(xi, w, dd, Ob, s); wv = pf.min_var(C); k = len(wv)
    X = pf.simulate(xi, w, dd, Ob, 400_000, rng, s); D = X - X.mean(0); del X
    wm = rp.min_mad_dual(pf.simulate(xi, w, dd, Ob, 400_000, rng, s))
    W = np.vstack([np.eye(k), rng.dirichlet(np.ones(k), 3000), rng.dirichlet(200 * wv + 0.05, 1000), wv, wm])
    mad = np.empty(len(W)); G1 = np.empty((len(W), k))
    for i0 in range(0, len(W), 100):
        Pc = D @ W[i0:i0 + 100].T
        mad[i0:i0 + 100] = np.abs(Pc).mean(0)
        G1[i0:i0 + 100] = (np.sign(Pc).T @ D) / len(D)
    sd = np.sqrt(np.einsum('ij,jk,ik->i', W, C, W)); g = np.log(mad / sd)
    G = G1 / mad[:, None] - (W @ C) / sd[:, None] ** 2
    gn = np.linalg.norm(G - G.mean(1, keepdims=True), axis=1)
    U = np.linalg.svd(np.eye(k) - np.ones((k, k)) / k)[0][:, :k - 1]
    lamT = np.linalg.eigvalsh(U.T @ C @ U).min(); qmax = np.diag(C).max(); qv = wv @ C @ wv
    mu = lamT / qmax; osc = g.max() - g.min(); rho = min(np.sqrt(2 * osc / mu), np.sqrt(2))
    dist = np.linalg.norm(W - wv, axis=1); Lr = gn[dist <= rho].max()
    Dobs = np.linalg.norm(wm - wv); fobs = 0.5 * np.log((wm @ C @ wm) / qv); gv, gm = g[-2], g[-1]
    diag.append(dict(h=h, scale=s, port_sd=np.sqrt(qv), r_min=np.exp(g.min()), r_max=np.exp(g.max()),
                     r_range_pct=100 * (np.exp(osc) - 1), r_wv=np.exp(gv), r_wm=np.exp(gm), lamT=lamT, qmax=qmax, mu=mu,
                     mu_local=lamT / qv, rho=rho, L_global=gn.max(), L_rho=Lr, n_in_ball=int((dist <= rho).sum()),
                     bound_dist=2 * Lr / mu, bound_madgap_pct=100 * (np.exp(Lr ** 2 / (2 * mu)) - 1),
                     bound_sdgap_pct=100 * (np.exp(2 * Lr ** 2 / mu) - 1), bound_sdgap_first_pct=100 * (np.exp(osc) - 1),
                     obs_dist=Dobs, obs_sdgap_pct=100 * (np.exp(fobs) - 1), L_eff=abs(gv - gm) / Dobs,
                     mu_eff=2 * fobs / Dobs ** 2))
    del D
pd.DataFrame(diag).to_csv(os.path.join(OUT, 'rev_rw_diagnostics.csv'), index=False)

# (3) convergence in the number of optimization scenarios
rng = np.random.default_rng(31)
conv = []
for h, s in [('quarterly', 1.0), ('quarterly', 4.0)]:
    xi, w, al, dd, Ob, _ = cals[h]
    E, C = pf.exact_cov(xi, w, dd, Ob, s); wv = pf.min_var(C)
    w_ref = rp.min_mad_dual(pf.simulate(xi, w, dd, Ob, 2_000_000, rng, s))
    Xe = pf.simulate(xi, w, dd, Ob, 2_000_000, rng, s); De = Xe - Xe.mean(0); del Xe
    madfun = lambda ww: np.abs(De @ ww).mean()
    mad_ref = madfun(w_ref); madv = madfun(wv)
    for S in [2500, 5000, 10000, 20000, 40000, 80000, 160000, 320000]:
        for r_ in range(10):
            wm = rp.min_mad_dual(pf.simulate(xi, w, dd, Ob, S, rng, s))
            conv.append(dict(h=h, scale=s, S=S, rep=r_, dist_ref=100 * 0.5 * np.abs(wm - w_ref).sum(),
                             excess_mad=100 * (madfun(wm) / mad_ref - 1), gap_mad=100 * (madv / madfun(wm) - 1),
                             gap_mad_ref=100 * (madv / mad_ref - 1),
                             gap_sd_exact=100 * (np.sqrt(wm @ C @ wm / (wv @ C @ wv)) - 1)))
    del De
pd.DataFrame(conv).to_csv(os.path.join(OUT, 'rev_portfolio_convergence.csv'), index=False)

# (4) calibration: effect of the shrinkage on the margins, and sensitivity of the comparison
rng = np.random.default_rng(57)
marg, sens = [], []
gross = lambda xi, w, a: (*lsn.lsn_mean_sd(xi, w, a), lsn.lsn_mad(xi, w, a))
for h in ['monthly', 'quarterly', 'annual']:
    Y = log_returns(h)[SECT].values
    Rg = np.corrcoef(np.exp(Y), rowvar=False)
    pars = np.array([pf.fit_sn(Y[:, i]) for i in range(9)])
    for v in ['shrink', 'shrink_refit', 'clip', 'half', 'lognormal']:
        cal, info = rp.calibrate_variant(Y, v)
        xi, w, al, dd, Ob, _ = cal
        E, C = pf.exact_cov(xi, w, dd, Ob)
        Rimp = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); iu = np.triu_indices(9, 1)
        if v in ('shrink', 'shrink_refit'):
            for i, tk in enumerate(SECT):
                a0 = pars[i, 2]
                ll0 = -nll_sn([pars[i, 0], np.log(pars[i, 1]), a0], Y[:, i]); ll1 = -nll_sn([xi[i], np.log(w[i]), al[i]], Y[:, i])
                m0 = gross(*pars[i]); m1 = gross(xi[i], w[i], al[i])
                marg.append(dict(h=h, variant=v, tk=tk, a_ml=a0, a_used=al[i], skew_ml=sn_skew(a0), skew_used=sn_skew(al[i]),
                                 dloglik=ll0 - ll1, dmean_bp=1e4 * (m1[0] - m0[0]), dsd_pct=100 * (m1[1] / m0[1] - 1),
                                 dmad_pct=100 * (m1[2] / m0[2] - 1)))
        wv, out = rp.replicate(cal, 5, rng)
        d = pd.DataFrame(out)
        sens.append(dict(h=h, variant=v, shrink=info['shrink'], max_corr_err_logret=info['max_corr_err'],
                         max_corr_err_gross=np.abs(Rimp - Rg)[iu].max(), mean_corr_err_gross=np.abs(Rimp - Rg)[iu].mean(),
                         gap_mad=d.gap_mad.mean(), gap_mad_sd=d.gap_mad.std(), gap_sd_exact=d.gap_sd_exact.mean(),
                         gap_sd_exact_sd=d.gap_sd_exact.std(), turnover=d.turnover.mean(), wv=np.round(wv, 3).tolist()))
pd.DataFrame(marg).to_csv(os.path.join(OUT, 'rev_calibration_marginals.csv'), index=False)
pd.DataFrame(sens).to_csv(os.path.join(OUT, 'rev_calibration_sensitivity.csv'), index=False)
