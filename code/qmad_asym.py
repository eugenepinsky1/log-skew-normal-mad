"""Asymptotic covariance of the Q-MAD and WQ-MAD estimators of LSN(xi, w, a), and efficiency
relative to maximum likelihood on log-returns.

Influence functions:  IF(Q_j) = (p_j - 1{x <= q_j}) / f(q_j);
  Q-MAD:  IF(d_j) = |x - q_j| - D_j + (2 p_j - 1) IF(Q_j)
  WQ-MAD: IF(d_j) = min(|x-q_j|, t) - D_j + {2F(q_j) - F(q_j - t) - F(q_j + t)} IF(Q_j) + P(|X-q_j|>t) IF(t),
          with t = k (q_3 - q_1) and IF(t) = k {IF(Q_3) - IF(Q_1)}.
  s_j = log(d_j / Q_2):  IF(s_j) = IF(d_j)/D_j - IF(Q_2)/q_2.
  theta = (log w, a) solves least squares of log B(theta) on s:  IF(theta) = (G'G)^{-1} G' IF(s).
  xi = log Q_2 - w z_2(a):  IF(xi) = IF(Q_2)/q_2 - d(w z_2)/d theta . IF(theta).
The covariance of the IF vector is computed by Monte Carlo (N = 4e6 draws) and checked by simulation.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import integrate
from scipy.stats import norm
import qmad_fast as qf
from lsn import sn_cdf

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
K = 1.5


def F_X(x, w, a):
    return sn_cdf(np.log(np.maximum(x, 1e-300)) / w, a) * (x > 0)


def f_X(x, w, a):
    z = np.log(x) / w
    return 2 * norm.pdf(z) * norm.cdf(a * z) / (w * x)


def if_vectors(x, w, a, k=None):
    z = qf.zq(a); q = np.exp(w * z); P = qf.P
    IFQ = np.stack([(P[j] - (x <= q[j])) / f_X(q[j], w, a) for j in range(3)])
    if k is None:
        D = qf.M(q, w, a)
        IFd = np.stack([np.abs(x - q[j]) - D[j] + (2 * P[j] - 1) * IFQ[j] for j in range(3)])
    else:
        t = k * (q[2] - q[0]); IFt = k * (IFQ[2] - IFQ[0])
        D = t + qf.M(q, w, a) - 0.5 * (qf.M(q + t, w, a) + qf.M(q - t, w, a))
        IFd = np.stack([np.minimum(np.abs(x - q[j]), t) - D[j]
                        + (2 * F_X(q[j], w, a) - F_X(q[j] - t, w, a) - F_X(q[j] + t, w, a)) * IFQ[j]
                        + (1 - F_X(q[j] + t, w, a) + F_X(q[j] - t, w, a)) * IFt for j in range(3)])
    IFs = IFd / D[:, None] - IFQ[1] / q[1]
    th = np.array([np.log(w), a]); e = 1e-6
    G = np.column_stack([(np.log(qf.Bfun(np.exp(th[0] + e * (i == 0)), th[1] + e * (i == 1), k))
                          - np.log(qf.Bfun(np.exp(th[0] - e * (i == 0)), th[1] - e * (i == 1), k))) / (2 * e)
                         for i in range(2)])
    IFth = np.linalg.solve(G.T @ G, G.T @ IFs)
    g2 = np.array([w * z[1], w * (qf.zq(a + e)[1] - qf.zq(a - e)[1]) / (2 * e)])  # d(w z2)/d(log w, a)
    IFxi = IFQ[1] / q[1] - g2 @ IFth
    return np.vstack([IFxi, w * IFth[0], IFth[1]])          # (xi, w, a)


def asy_cov(w, a, k=None, N=4_000_000, seed=0):
    rng = np.random.default_rng(seed); d = a / np.sqrt(1 + a * a)
    zz = d * np.abs(rng.standard_normal(N)) + np.sqrt(1 - d * d) * rng.standard_normal(N)
    V = if_vectors(np.exp(w * zz), w, a, k)
    return np.cov(V)


def fisher_ml(w, a):
    """Inverse Fisher information of the SN(xi, w, a) MLE on log-returns (per observation)."""
    zeta = lambda u: np.exp(norm.logpdf(u) - norm.logcdf(u))
    def s(z):
        return np.array([(z - a * zeta(a * z)) / w, (-1 + z * z - a * z * zeta(a * z)) / w, z * zeta(a * z)])
    I = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            I[i, j] = I[j, i] = integrate.quad(lambda z: s(z)[i] * s(z)[j] * 2 * norm.pdf(z) * norm.cdf(a * z),
                                               -12, 12, limit=400, points=[0])[0]
    return np.linalg.inv(I)


if __name__ == '__main__':
    rows = []
    for w in [0.04, 0.08, 0.15]:
        for a in [-1.0, -2.5, -5.0]:
            Vml = fisher_ml(w, a)
            Vq = asy_cov(w, a); Vw = asy_cov(w, a, K)
            for i, par in enumerate(['xi', 'w', 'a']):
                rows.append(dict(w=w, a=a, par=par, sd_ml=np.sqrt(Vml[i, i]), sd_qmad=np.sqrt(Vq[i, i]),
                                 sd_wqmad=np.sqrt(Vw[i, i]), eff_qmad=Vml[i, i] / Vq[i, i], eff_wqmad=Vml[i, i] / Vw[i, i]))
            print(pd.DataFrame(rows[-3:]).round(3).to_string(index=False), flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, 'qmad_asym.csv'), index=False)
    # simulation check at w = 0.08, a = -2.5, n = 1410 (weekly size) and n = 324
    rng = np.random.default_rng(3); w, a = 0.08, -2.5; d = a / np.sqrt(1 + a * a); chk = []
    for n in [1410, 324]:
        est = []
        for r in range(400):
            zz = d * np.abs(rng.standard_normal(n)) + np.sqrt(1 - d * d) * rng.standard_normal(n)
            x = np.exp(w * zz)
            est.append(list(qf.fit(x)[:3]) + list(qf.fit(x, K)[:3]))
        est = np.array(est)
        Vq, Vw = asy_cov(w, a), asy_cov(w, a, K)
        chk.append(dict(n=n, sim_sd_a_q=est[:, 2].std(), asy_sd_a_q=np.sqrt(Vq[2, 2] / n),
                        sim_sd_w_q=est[:, 1].std(), asy_sd_w_q=np.sqrt(Vq[1, 1] / n),
                        sim_sd_a_w=est[:, 5].std(), asy_sd_a_w=np.sqrt(Vw[2, 2] / n),
                        med_a_q=np.median(est[:, 2]), med_a_w=np.median(est[:, 5]),
                        at_bound=(np.abs(est[:, [2, 5]]) > 49).mean(0).tolist()))
        print(chk[-1], flush=True)
    pd.DataFrame(chk).to_csv(os.path.join(RES, 'qmad_asym_check.csv'), index=False)
