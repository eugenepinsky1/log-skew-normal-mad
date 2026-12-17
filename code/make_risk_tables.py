import json
"""Write tables/tab_es.tex, tables/tab_portfolio.tex and tables/tab_backtest.tex from results/."""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: os.path.join(HERE, '..', 'results', f)
T = lambda f: os.path.join(HERE, '..', 'tables', f)
pct = lambda x: f'${100 * x:.1f}$'

# ---- in-sample ES by fund ----
d = pd.read_csv(R('es_insample.csv'))
order = ['XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLU', 'XLV', 'XLY', 'SPY', 'EW']
L = [r'\begin{tabular}{lccccccccc}', r'\toprule',
     r' & \multicolumn{3}{c}{Monthly} & \multicolumn{3}{c}{Quarterly} & \multicolumn{3}{c}{Annual}\\',
     r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
     r'Fund & Emp. & LN & LSN & Emp. & LN & LSN & Emp. & LN & LSN\\', r'\midrule']
for tk in order:
    row = [tk]
    for h in ['monthly', 'quarterly', 'annual']:
        r = d[(d.h == h) & (d.tk == tk)].iloc[0]
        row += [pct(r.emp), pct(r.ln), pct(r.lsn)]
    if tk == 'EW': L.append(r'\midrule')
    L.append(' & '.join(row) + r'\\')
L.append(r'\midrule')
row = [r'Median ratio to Emp.']
for h in ['monthly', 'quarterly', 'annual']:
    s = d[d.h == h]
    row += ['', f'{(s.ln / s.emp).median():.2f}', f'{(s.lsn / s.emp).median():.2f}']
L.append(' & '.join(row) + r'\\')
L += [r'\bottomrule', r'\end{tabular}']
open(T('tab_es.tex'), 'w').write('\n'.join(L) + '\n')

# ---- portfolio ----
o = json.load(open(R('portfolio.json')))
L = [r'\begin{tabular}{lccccccc}', r'\toprule',
     r' & & \multicolumn{3}{c}{Model (simulated)} & \multicolumn{3}{c}{Historical (in sample)}\\',
     r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
     r'Horizon & $\hat\omega$ (median) & MAD gap & SD gap & Turnover & MAD gap & SD gap & Turnover\\', r'\midrule']
for h in ['monthly', 'quarterly', 'annual']:
    r = o[h]; c = r['compare']; hi = r['historical']
    L.append(f"{h.capitalize()} & {np.median(r['omega']):.3f} & {c['gap_mad']:.3f} & {c['gap_sd']:.3f} & {100 * c['turnover']:.1f} & "
             f"{hi['gap_mad']:.2f} & {hi['gap_sd']:.2f} & {100 * hi['turnover']:.1f}" + r'\\')
L.append(r'\midrule')
for k, r in o['scaling'].items():
    if k == '1.0': continue
    L.append(f"Quarterly, $\\omega\\times{float(k):g}$ & -- & {r['gap_mad']:.3f} & {r['gap_sd']:.3f} & {100 * r['turnover']:.1f} & & & " + r'\\')
L += [r'\bottomrule', r'\end{tabular}']
open(T('tab_portfolio.tex'), 'w').write('\n'.join(L) + '\n')

U = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'portes_univariate.json')))
L = [r'\begin{tabular}{lcccccccc}', r'\toprule',
     r' & \multicolumn{4}{c}{Minimum-variance portfolio} & \multicolumn{4}{c}{Equal-weight portfolio}\\',
     r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
     r'Horizon & Emp. & LN & LSN & LSN-1 & Emp. & LN & LSN & LSN-1\\', r'\midrule']
for h in ['monthly', 'quarterly', 'annual']:
    a = o[h]['es_minvar']; b = o[h]['es_equal']; ua = U[f'{h}_minvar']; ub = U[f'{h}_equal']
    L.append(f"{h.capitalize()} & {pct(a['empirical'])} & {pct(a['lognormal'])} & {pct(a['lsn'])} & {pct(ua['lsn_univ'])} & {pct(b['empirical'])} & {pct(b['lognormal'])} & {pct(b['lsn'])} & {pct(ub['lsn_univ'])}" + r'\\')
L += [r'\bottomrule', r'\end{tabular}']
open(T('tab_portes.tex'), 'w').write('\n'.join(L) + '\n')

# ---- backtest ----
if os.path.exists(R('backtest_summary.csv')):
    b = pd.read_csv(R('backtest_summary.csv'))
    fp = lambda p: '$<0.001$' if p < 0.001 else f'{p:.3f}'
    L = [r'\begin{tabular}{llccccccc}', r'\toprule',
         r' & & & \multicolumn{3}{c}{Log-normal} & \multicolumn{3}{c}{Log-skew-normal}\\',
         r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
         r'Horizon & Series & $p$ & Exc. (\%) & $p_{\rm Kupiec}$ & $Z_2$ ($p$) & Exc. (\%) & $p_{\rm Kupiec}$ & $Z_2$ ($p$)\\', r'\midrule']
    for h in ['monthly', 'quarterly']:
        for g, lab in [('funds', 'Ten funds'), ('EW', 'EW')]:
            for p in [0.05, 0.025]:
                x = b[(b.h == h) & (b.group == g) & (b.p == p)]
                ln = x[x.model == 'ln'].iloc[0]; ls = x[x.model == 'lsn'].iloc[0]
                L.append(f"{h.capitalize()} & {lab} ({ln.n}) & {100 * p:g}\\% & {100 * ln.rate:.1f} & {fp(ln.kupiec_p)} & ${ln.z2:.2f}$ ({fp(ln.z2_p)}) & "
                         f"{100 * ls.rate:.1f} & {fp(ls.kupiec_p)} & ${ls.z2:.2f}$ ({fp(ls.z2_p)})" + r'\\')
        if h == 'monthly': L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(T('tab_backtest.tex'), 'w').write('\n'.join(L) + '\n')
print('tables written')
