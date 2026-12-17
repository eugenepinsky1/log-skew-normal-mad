"""Write the LaTeX tables in ../tables from the CSV files in ../results."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from lsn import sn_ratio

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = lambda f: pd.read_csv(os.path.join(ROOT, 'results', f))
def W(name, s):
    open(os.path.join(ROOT, 'tables', name), 'w').write(s); print('wrote tables/' + name)

# Table 1: MAD/SD range
b = R('band.csv')
A = np.concatenate([-np.logspace(2.5, -2, 120), [0.0], np.logspace(-2, 2.5, 120)])
sn = np.array([sn_ratio(a) for a in A])
lines = [r'\begin{tabular}{ccccc}', r'\toprule',
         r'$\omega$ & $\min_\alpha r$ & $\sup_\alpha r$ & $r$ at $\alpha=0$ (log-normal) & Width (\%)\\', r'\midrule',
         rf'$\to0$ (skew-normal) & {sn.min():.5f} & {sn.max():.5f} & {np.sqrt(2/np.pi):.5f} & {100*(sn.max()/sn.min()-1):.2f}\\']
for _, r in b.iterrows():
    lines.append(rf"{r.w:g} & {r.ratio_min:.5f} & {r.ratio_max:.5f} & {r.ratio_lognormal:.5f} & {r.width_pct:.2f}\\")
lines += [r'\bottomrule', r'\end{tabular}']
W('tab_band.tex', '\n'.join(lines) + '\n')

# Table 2: summary by horizon
d = R('lsn_results.csv')
order = ['daily', 'weekly', 'monthly', 'quarterly', 'annual']
lines = [r'\begin{tabular}{lcccccccc}', r'\toprule',
         r' & & \multicolumn{3}{c}{Median skewness} & Median & \multicolumn{3}{c}{Rejections of $\alpha=0$}\\',
         r'\cmidrule(lr){3-5}\cmidrule(lr){7-9}',
         r'Horizon & $n$ & Log & Simple & Log-normal & $\hat\nu$ & $\chi^2_1$ & Bootstrap & ST vs.\ $t$\\',
         r'\midrule']
for h in order:
    g = d[d.h == h]
    boot = '---' if g.p_sn_boot.isna().all() else f"{(g.p_sn_boot < .05).sum()}/10"
    lines.append(rf"{h.capitalize()} & {g.n.iloc[0]} & ${g.skew_log.median():+.2f}$ & ${g.skew_simple.median():+.2f}$ & "
                 rf"${g.lognormal_implied_skew.median():+.2f}$ & {g.nu_st.median():.1f} & {(g.p_sn_chi2 < .05).sum()}/10 & {boot} & "
                 rf"{(g.p_skewt_vs_t < .05).sum()}/10\\")
lines += [r'\bottomrule', r'\end{tabular}']
W('tab_horizons.tex', '\n'.join(lines) + '\n')

# Table 3: per fund, monthly and quarterly
def fmt_p(p):
    if np.isnan(p): return '---'
    return f'{p:.3f}' if p >= 0.001 else '$<$0.001'
lines = [r'\begin{tabular}{lcccccccc}', r'\toprule',
         r' & \multicolumn{4}{c}{Monthly ($n=324$)} & \multicolumn{4}{c}{Quarterly ($n=108$)}\\',
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         r'Fund & Skew & $\hat\alpha$ & $p_{\rm boot}$ & $p_{\rm ST}$ & Skew & $\hat\alpha$ & $p_{\rm boot}$ & $p_{\rm ST}$\\', r'\midrule']
for t in d.tk.unique():
    m = d[(d.h == 'monthly') & (d.tk == t)].iloc[0]; q = d[(d.h == 'quarterly') & (d.tk == t)].iloc[0]
    lines.append(rf"{t} & ${m.skew_log:+.2f}$ & ${m.a_sn:+.2f}$ & {fmt_p(m.p_sn_boot)} & {fmt_p(m.p_skewt_vs_t)} & "
                 rf"${q.skew_log:+.2f}$ & ${q.a_sn:+.2f}$ & {fmt_p(q.p_sn_boot)} & {fmt_p(q.p_skewt_vs_t)}\\")
lines += [r'\bottomrule', r'\end{tabular}']
W('tab_funds.tex', '\n'.join(lines) + '\n')

# Table 4: robustness
r = R('robust_excl_2008_2020.csv')
lines = [r'\begin{tabular}{lcccc}', r'\toprule',
         r'Horizon & $n$ & Median skewness (log) & Negative & Rejections of $\alpha=0$ ($\chi^2_1$, 5\%)\\', r'\midrule']
for h in ['monthly', 'quarterly']:
    g = r[r.h == h]
    lines.append(rf"{h.capitalize()} & {g.n.iloc[0]} & ${g.skew_log.median():+.2f}$ & {(g.skew_log < 0).sum()}/10 & {(g.p_sn_chi2 < .05).sum()}/10\\")
lines += [r'\bottomrule', r'\end{tabular}']
W('tab_robust.tex', '\n'.join(lines) + '\n')
