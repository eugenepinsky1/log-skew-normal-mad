"""Figures: (1) MAD/SD range of the log-skew-normal vs. volatility; (2) skewness by horizon."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lsn import lsn_ratio, sn_ratio

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#1f1f1e', '#8a8984'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK})

# Figure 1
w = np.linspace(0.005, 1.0, 80)
A = np.concatenate([-np.logspace(2.5, -2, 60), [0.0], np.logspace(-2, 2.5, 60)])
R = np.array([[lsn_ratio(x, a) for a in A] for x in w])
sn = np.array([sn_ratio(a) for a in A])
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.axhspan(sn.min(), sn.max(), color=MUTED, alpha=0.18, lw=0)
ax.text(0.99, sn.max() + 0.004, 'skew-normal band', ha='right', color=MUTED, fontsize=8)
ax.fill_between(w, R.min(1), R.max(1), color=BLUE, alpha=0.15, lw=0)
ax.plot(w, R.max(1), color=BLUE, lw=2, label=r'range over shape $\alpha$')
ax.plot(w, R.min(1), color=BLUE, lw=2)
ax.plot(w, R[:, len(A) // 2], color=ORANGE, lw=2, ls='--', label=r'log-normal ($\alpha=0$)')
ax.set_xlabel(r'log-volatility $\omega$'); ax.set_ylabel('MAD / SD')
ax.legend(frameon=False, loc='lower left'); ax.grid(axis='y', color='#e6e5e0', lw=0.6)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'figures', 'fig_band.pdf')); fig.savefig(os.path.join(ROOT, 'figures', 'fig_band.png'), dpi=200)

# Figure 2
d = pd.read_csv(os.path.join(ROOT, 'results', 'lsn_results.csv'))
order = ['daily', 'weekly', 'monthly', 'quarterly', 'annual']
x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.axhline(0, color=MUTED, lw=0.8)
for i, h in enumerate(order):
    g = d[d.h == h]
    ax.scatter(np.full(len(g), i - 0.08), g.skew_simple, s=14, color=BLUE, alpha=0.45, lw=0)
    ax.scatter(np.full(len(g), i + 0.08), g.lognormal_implied_skew, s=14, color=ORANGE, alpha=0.45, lw=0)
med = d.groupby('h').median(numeric_only=True).loc[order]
ax.plot(x - 0.08, med.skew_simple, color=BLUE, lw=2, marker='o', ms=5, label='observed (simple returns)')
ax.plot(x + 0.08, med.lognormal_implied_skew, color=ORANGE, lw=2, marker='o', ms=5, label='implied by log-normal prices')
ax.set_xticks(x, [h.capitalize() for h in order]); ax.set_ylabel('skewness of simple returns')
ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2); ax.grid(axis='y', color='#e6e5e0', lw=0.6)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'figures', 'fig_skew.pdf')); fig.savefig(os.path.join(ROOT, 'figures', 'fig_skew.png'), dpi=200)
print('wrote figures/fig_band.pdf, figures/fig_skew.pdf')
