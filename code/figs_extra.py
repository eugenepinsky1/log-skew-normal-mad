"""Additional figures: fitted tails, in-sample ES, VaR forecasts over time, Q-MAD intervals, benchmark comparison."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from lsn import sn_cdf
from portfolio import fit_sn
from backtest import series

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = lambda f: os.path.join(ROOT, 'results', f)
BLUE, ORANGE, INK, MUTED, GRID, GRAY = '#2a78d6', '#eb6834', '#1f1f1e', '#8a8984', '#e6e5e0', '#b8b7b1'
VIOLET, AQUA = '#6250d6', '#1baf7a'   # estimator colours (never shown with BLUE/ORANGE)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'legend.frameon': False})


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'figures', name + '.pdf'))
    fig.savefig(os.path.join(ROOT, 'figures', name + '.png'), dpi=200); plt.close(fig)


def fig_tail():
    """Quarterly simple returns of the EW portfolio: histogram with fitted LN and LSN densities; left tail of the CDF."""
    L, _ = series()['quarterly']; y = L['EW'].values; r = np.expm1(y)
    m, s = y.mean(), y.std(ddof=1); xi, w, a = fit_sn(y)
    x = np.linspace(-0.45, 0.35, 600); ly = np.log1p(x)
    f_ln = norm.pdf(ly, m, s) / (1 + x)
    zz = (ly - xi) / w; f_lsn = 2 * norm.pdf(zz) * norm.cdf(a * zz) / (w * (1 + x))
    F_ln = norm.cdf(ly, m, s); F_lsn = sn_cdf(zz, a)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax[0].hist(r, bins=24, density=True, color=GRAY, edgecolor='white', lw=0.6, label='observed')
    ax[0].plot(x, f_ln, color=ORANGE, lw=2, ls='--', label='log-normal')
    ax[0].plot(x, f_lsn, color=BLUE, lw=2, label=f'log-skew-normal ($\\hat\\alpha={a:.1f}$)')
    ax[0].set_xlabel('quarterly simple return'); ax[0].set_ylabel('density'); ax[0].legend(loc='upper left', fontsize=8)
    ax[0].set_title('(a) Distribution', loc='left', fontsize=9)
    rs = np.sort(r); Fe = (np.arange(1, len(rs) + 1) - 0.5) / len(rs); k = Fe <= 0.25
    xt = np.linspace(-0.40, rs[k].max(), 300); lt = np.log1p(xt)
    ax[1].plot(xt, norm.cdf(lt, m, s), color=ORANGE, lw=2, ls='--', label='log-normal')
    ax[1].plot(xt, sn_cdf((lt - xi) / w, a), color=BLUE, lw=2, label='log-skew-normal')
    ax[1].scatter(rs[k], Fe[k], s=16, color=INK, zorder=3, label='observed', lw=0)
    ax[1].set_yscale('log'); ax[1].set_xlabel('quarterly simple return'); ax[1].set_ylabel('cumulative probability (log scale)')
    ax[1].set_title('(b) Left tail', loc='left', fontsize=9); ax[1].legend(loc='lower right', fontsize=8)
    ax[1].grid(color=GRID, lw=0.6)
    save(fig, 'fig_tail')


def fig_es():
    d = pd.read_csv(R('es_insample.csv'))
    hs = ['monthly', 'quarterly']
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for j, h in enumerate(hs):
        g = d[d.h == h].reset_index(drop=True); yy = np.arange(len(g))[::-1]
        for i, row in g.iterrows():
            ax[j].plot([100 * row.ln, 100 * row.emp], [yy[i]] * 2, color=GRID, lw=2, zorder=1)
        ax[j].scatter(100 * g.ln, yy, s=40, color=ORANGE, label='log-normal', zorder=3, edgecolor='white', lw=1)
        ax[j].scatter(100 * g.lsn, yy, s=40, color=BLUE, label='log-skew-normal', zorder=3, edgecolor='white', lw=1)
        ax[j].scatter(100 * g.emp, yy, s=40, marker='D', color=INK, label='empirical', zorder=4, edgecolor='white', lw=1)
        ax[j].set_yticks(yy, g.tk); ax[j].set_xlabel('5% expected shortfall (%)'); ax[j].grid(axis='x', color=GRID, lw=0.6)
        ax[j].set_title(f'({"ab"[j]}) {h.capitalize()}', loc='left', fontsize=9)
    ax[0].legend(loc='lower center', bbox_to_anchor=(1.05, 1.06), ncol=3, fontsize=8)
    save(fig, 'fig_es')


def fig_var_ts():
    d = pd.read_csv(R('backtest_forecasts.csv')); d = d[(d.h == 'monthly') & (d.tk == 'EW')].sort_values('t')
    L, _ = series()['monthly']; dates = L.index[d.t.values]
    p = 0.025
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(dates, 100 * d.r, width=25, color=GRAY, label='realized monthly return (EW)')
    ax.plot(dates, 100 * d[f'var_ln_{p}'], color=ORANGE, lw=1.6, ls='--', label='2.5% VaR, log-normal')
    ax.plot(dates, 100 * d[f'var_lsn_{p}'], color=BLUE, lw=1.6, label='2.5% VaR, log-skew-normal')
    e_ln = d.r < d[f'var_ln_{p}']; e_lsn = d.r < d[f'var_lsn_{p}']
    only = e_ln & ~e_lsn
    ax.scatter(dates[e_lsn.values], 100 * d.r[e_lsn], s=30, color=INK, zorder=4, label='breach of both')
    ax.scatter(dates[only.values], 100 * d.r[only], s=36, facecolor='white', edgecolor=ORANGE, lw=1.6, zorder=4,
               label='breach of log-normal only')
    ax.axhline(0, color=MUTED, lw=0.6); ax.set_ylabel('return (%)'); ax.grid(axis='y', color=GRID, lw=0.6)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=7.5, ncol=3)
    save(fig, 'fig_var_ts')


def fig_qmadci():
    d = pd.read_csv(R('qmad_boot.csv'))
    hs = ['weekly', 'monthly']
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for j, h in enumerate(hs):
        g = d[d.h == h].reset_index(drop=True); yy = np.arange(len(g))[::-1]
        lo, hi = (-5, 3) if h == 'weekly' else (-10, 6)
        ax[j].axvline(0, color=MUTED, lw=0.8)
        for col, c, dy, lab in [(('a_q', 'q_lo', 'q_hi'), VIOLET, 0.17, 'Q-MAD'), (('a_w', 'w_lo', 'w_hi'), AQUA, -0.17, 'WQ-MAD')]:
            a_, l_, h_ = g[col[0]], g[col[1]], g[col[2]]
            ax[j].hlines(yy + dy, l_.clip(lo, hi), h_.clip(lo, hi), color=c, lw=2)
            ax[j].scatter(a_.clip(lo, hi), yy + dy, s=24, color=c, zorder=3, label=lab)
            cl, ch = l_ < lo, h_ > hi
            ax[j].scatter(np.full(cl.sum(), lo), (yy + dy)[cl], marker='<', s=22, color=c, zorder=3)
            ax[j].scatter(np.full(ch.sum(), hi), (yy + dy)[ch], marker='>', s=22, color=c, zorder=3)
        ax[j].scatter(g.a_ml, yy, s=34, marker='D', color=INK, zorder=4, label='ML', edgecolor='white', lw=1)
        ax[j].set_yticks(yy, g.tk); ax[j].set_xlim(lo - 0.3, hi + 0.3); ax[j].set_xlabel(r'shape $\alpha$ (95% bootstrap interval)')
        ax[j].set_title(f'({"ab"[j]}) {h.capitalize()}', loc='left', fontsize=9); ax[j].grid(axis='x', color=GRID, lw=0.6)
    ax[0].legend(loc='lower center', bbox_to_anchor=(1.05, 1.06), ncol=3, fontsize=8)
    save(fig, 'fig_qmadci')


def fig_bench():
    order = ['LN', 'LSN', 'GARCH-N', 'GARCH-SN', 'HS', 'CF', 'ST', 'GARCH-ST']
    sets = [(u, lab) for u, lab in [('etf', 'Sector ETFs'), ('ff5', 'Industries 1926–2020')] if os.path.exists(R(f'bench_{u}_eval.csv'))]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    yy = np.arange(len(order))[::-1]; off = {'etf': 0.15, 'ff5': -0.15}; mk = {'etf': 'o', 'ff5': 's'}
    for u, lab in sets:
        e = pd.read_csv(R(f'bench_{u}_eval.csv')); e = e[(e.h == 'monthly') & (e.p == 0.025)].set_index('model').reindex(order)
        col = [ORANGE if m in ('LN', 'GARCH-N') else BLUE if m in ('LSN', 'GARCH-SN') else GRAY for m in order]
        ax[0].scatter(100 * e.rate, yy + off[u], s=34, c=col, marker=mk[u], edgecolor=INK, lw=0.6, zorder=3, label=lab)
        ax[1].scatter(e.z2, yy + off[u], s=34, c=col, marker=mk[u], edgecolor=INK, lw=0.6, zorder=3, label=lab)
    ax[0].axvline(2.5, color=MUTED, lw=1, ls=':'); ax[1].axvline(0, color=MUTED, lw=1, ls=':')
    ax[0].set_yticks(yy, order); ax[0].set_xlabel('VaR exceedance rate (%), nominal 2.5%')
    ax[1].set_xlabel(r'Acerbi–Székely $Z_2$ (0 = correct ES)')
    for a_ in ax: a_.grid(axis='x', color=GRID, lw=0.6)
    ax[0].set_title('(a) Frequency of tail losses', loc='left', fontsize=9); ax[1].set_title('(b) Size of tail losses', loc='left', fontsize=9)
    h = [plt.Line2D([], [], marker=mk[u], ls='', color=MUTED, markeredgecolor=INK, label=lab) for u, lab in sets]
    ax[0].legend(handles=h, loc='center right', bbox_to_anchor=(1.0, 0.3), fontsize=8)
    save(fig, 'fig_bench')


def fig_eff():
    d = pd.read_csv(R('qmad_eff_curve.csv'))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for j, (par, lab) in enumerate([('xi', r'location $\xi$'), ('w', r'scale $\omega$'), ('a', r'shape $\alpha$')]):
        g = d[d.par == par].sort_values('a')
        for side in (g.a < 0, g.a > 0):
            ax[j].plot(g.a[side], g.eff_q[side], color=VIOLET, lw=2, marker='o', ms=3.5, label='Q-MAD' if side.iloc[0] else None)
            ax[j].plot(g.a[side], g.eff_w[side], color=AQUA, lw=2, marker='o', ms=3.5, label='WQ-MAD' if side.iloc[0] else None)
        ax[j].set_title(f'({"abc"[j]}) {lab}', loc='left', fontsize=9); ax[j].set_xlabel(r'true shape $\alpha$')
        ax[j].grid(color=GRID, lw=0.6); ax[j].set_ylim(0, 0.62)
    ax[0].set_ylabel('efficiency relative to ML'); ax[2].legend(loc='upper right', fontsize=8)
    save(fig, 'fig_eff')


if __name__ == '__main__':
    for f in (sys.argv[1:] or ['tail', 'es', 'var_ts', 'qmadci', 'eff', 'bench']):
        globals()['fig_' + f](); print('fig', f)
