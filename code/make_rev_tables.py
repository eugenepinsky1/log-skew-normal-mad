"""Write the LaTeX tables added or changed in the revision from the CSV files in results/.
Usage: python3 make_rev_tables.py RESULTS_DIR TABLES_DIR"""
import os, sys, json
import numpy as np, pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'results')
TAB = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', 'tables')
rd = lambda f: pd.read_csv(os.path.join(RES, f))
TK = ['XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLU', 'XLV', 'XLY', 'SPY']
H = ['weekly', 'monthly', 'quarterly']


def write(name, body):
    with open(os.path.join(TAB, name), 'w') as f:
        f.write(body)


def sci(x):
    if not np.isfinite(x):
        return '--'
    m, e = f'{x:.1e}'.split('e')
    return f'${m}\\cdot10^{{{int(e)}}}$'


def num(x, d=2, sign=True):
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return f'${s}$'


# ---------- Jacobian conditioning
ja = rd('rev_jacobian_grid.csv'); jd = rd('rev_jacobian_delta.csv')
ja['a'] = ja['a'].astype(str); jd['a'] = jd['a'].astype(float)
W = [0.05, 0.3, 1.0, 3.0]
A = [-np.inf, -1000, -50, -8, -2, -0.5, 0.5, 2, 8, 50, 1000, np.inf]
lines = ['\\begin{tabular}{r' + 'cc' * len(W) + '}', '\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{$\\omega={w:g}$}}' for w in W) + '\\\\',
         ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(W))),
         '$\\alpha$ & ' + ' & '.join(['$\\alpha$ & $\\delta$'] * len(W)) + '\\\\', '\\midrule']
for a in A:
    lab = '$-\\infty$' if a == -np.inf else ('$+\\infty$' if a == np.inf else f'${a:g}$')
    row = [lab]
    for w in W:
        if np.isfinite(a):
            v = ja[(np.isclose(ja.w, w)) & (ja.a.astype(float) == float(a))].sv_min_alpha
            row.append(sci(v.iloc[0]) if len(v) else '--')
        else:
            row.append('0')
        v = jd[(np.isclose(jd.w, w)) & (jd.a == a)].sv_min_delta
        row.append(sci(v.iloc[0]))
    lines.append(' & '.join(row) + '\\\\')
lines += ['\\bottomrule', '\\end{tabular}', '']
write('tab_jac.tex', '\n'.join(lines))

# ---------- efficiency by k
ek = rd('rev_eff_by_k.csv'); ek['k'] = ek['k'].astype(str)
lines = ['\\begin{tabular}{l' + 'ccc' * 3 + '}', '\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{$\\alpha={a:g}$}}' for a in [-1, -2.5, -5]) + '\\\\',
         '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}',
         '$k$ & ' + ' & '.join(['$\\xi$ & $\\omega$ & $\\alpha$'] * 3) + '\\\\', '\\midrule']
for k in ['none', '1.0', '1.5', '2.0', '3.0']:
    row = ['none (Q-MAD)' if k == 'none' else f'{float(k):g}']
    for a in [-1.0, -2.5, -5.0]:
        r = ek[(ek.k == k) & (ek.a == a)].iloc[0]
        row += [f'{r.eff_xi:.2f}', f'{r.eff_w:.2f}', f'{r.eff_a:.2f}']
    lines.append(' & '.join(row) + '\\\\')
lines += ['\\bottomrule', '\\end{tabular}', '']
write('tab_effk.tex', '\n'.join(lines))

# ---------- precision
pr = rd('rev_precision.csv')
groups = [('$10^{-4}$', pr.w == 1e-4), ('$10^{-3}$', pr.w == 1e-3), ('$0.01$--$1$', (pr.w >= 0.01) & (pr.w <= 1)),
          ('$2$--$5$', (pr.w >= 2) & (pr.w <= 5)), ('$7$', pr.w == 7), ('$10$', pr.w == 10),
          ('$7$, $\\alpha\\ge-0.5$', (pr.w == 7) & (pr.a >= -0.5)), ('$10$, $\\alpha\\ge-0.5$', (pr.w == 10) & (pr.a >= -0.5))]
lines = ['\\begin{tabular}{lccccc}', '\\toprule',
         '$\\omega$ & MAD (SciPy) & MAD (Owen $T$) & SD & $r$ & Theorem~\\ref{thm:mad} in $30$ digits\\\\', '\\midrule']
for lab, m in groups:
    d = pr[m]
    lines.append(' & '.join([lab] + [sci(d[c].max()) for c in ['err_mad_scipy', 'err_mad_owen', 'err_sd', 'err_r_owen']]
                            + [sci(d['err_formula_mp'].max())]) + '\\\\')
lines += ['\\bottomrule', '\\end{tabular}', '']
write('tab_precision.tex', '\n'.join(lines))

# ---------- boundary diagnostics
sens = rd('rev_qmad_sensitivity.csv'); bi = rd('rev_boot_iid.csv'); bb = rd('rev_boot_block.csv')
lines = ['\\begin{tabular}{llcccccc}', '\\toprule',
         ' & & Point & \\multicolumn{2}{c}{Bootstrap at bound (\\%)} & \\multicolumn{2}{c}{Negative (\\%)} & Changed\\\\',
         '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}',
         'Horizon & Estimator & at bound & i.i.d. & block & i.i.d. & block & by bound\\\\', '\\midrule']
for h in H:
    for est, lab in [('q', 'Q-MAD'), ('w', 'WQ-MAD')]:
        s = sens[sens.h == h]
        pt = int((s[f'{est}_a_50'].abs() >= 49.99).sum())
        ch = int(((s[f'{est}_a_20'] - s[f'{est}_a_50']).abs().gt(0.01) | (s[f'{est}_a_200'] - s[f'{est}_a_50']).abs().gt(0.01)
                  | (s[f'{est}_a_inf'] - s[f'{est}_a_50']).abs().gt(0.01)).sum())
        i, b = bi[bi.h == h], bb[bb.h == h]
        lines.append(' & '.join([h.capitalize() if est == 'q' else '', lab, f'{pt}/10',
                                 f'{100 * i[f"{est}_bound"].mean():.1f}', f'{100 * b[f"{est}_bound"].mean():.1f}',
                                 f'{100 * i[f"{est}_neg"].median():.0f}', f'{100 * b[f"{est}_neg"].median():.0f}',
                                 f'{ch}/10']) + '\\\\')
    if h != H[-1]:
        lines.append('\\midrule')
lines += ['\\bottomrule', '\\end{tabular}', '']
write('tab_boundary.tex', '\n'.join(lines))

# ---------- delta intervals, iid and block
sd_ = lambda a: a / np.sqrt(1 + a * a)
f2 = lambda x: f'{x:+.2f}'.replace('+-', '-')
lines = ['\\begin{tabular}{llcccccccc}', '\\toprule',
         ' & & \\multicolumn{4}{c}{Q-MAD} & \\multicolumn{4}{c}{WQ-MAD}\\\\',
         '\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}',
         'Horizon & Fund & $\\hat\\delta$ & i.i.d.\\ 95\\% & block 95\\% & $P_-$ & $\\hat\\delta$ & i.i.d.\\ 95\\% & block 95\\% & $P_-$\\\\',
         '\\midrule']
for h in H:
    for j, tk in enumerate(TK):
        s = sens[(sens.h == h) & (sens.tk == tk)].iloc[0]
        i = bi[(bi.h == h) & (bi.tk == tk)].iloc[0]; b = bb[(bb.h == h) & (bb.tk == tk)].iloc[0]
        row = [h.capitalize() if j == 0 else '', tk]
        for est in ['q', 'w']:
            row += [f'${f2(s[f"{est}_d_inf"])}$',
                    f'$[{f2(i[f"d{est}_lo"])}, {f2(i[f"d{est}_hi"])}]$',
                    f'$[{f2(b[f"d{est}_lo"])}, {f2(b[f"d{est}_hi"])}]$',
                    f'{b[f"{est}_neg"]:.2f}']
        lines.append(' & '.join(row) + '\\\\')
    if h != H[-1]:
        lines.append('\\midrule')
lines += ['\\bottomrule', '\\end{tabular}', '']
write('tab_qmadblock.tex', '\n'.join(lines))

# ---------- portfolio table with replications
rep = rd('rev_portfolio_replications.csv')
pj = json.load(open(os.path.join(RES, 'portfolio.json')))
ms = lambda s: f'{s.mean():.3f} ({s.std():.3f})'
lines = ['\\begin{tabular}{lccccccc}', '\\toprule',
         ' & & \\multicolumn{3}{c}{Model (simulated, 20 replications)} & \\multicolumn{3}{c}{Historical (in sample)}\\\\',
         '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}',
         'Horizon & $\\hat\\omega$ (median) & MAD gap & SD gap (exact) & Turnover & MAD gap & SD gap & Turnover\\\\', '\\midrule']
for h in ['monthly', 'quarterly', 'annual']:
    r = rep[(rep.h == h) & (rep.scale == 1.0)]; hj = pj[h]['historical']
    lines.append(' & '.join([h.capitalize(), f'{np.median(pj[h]["omega"]):.3f}', ms(r.gap_mad), ms(r.gap_sd_exact),
                             f'{r.turnover.mean():.1f} ({r.turnover.std():.1f})',
                             f'{hj["gap_mad"]:.2f}', f'{hj["gap_sd"]:.2f}', f'{100 * hj["turnover"]:.1f}']) + '\\\\')
lines.append('\\midrule')
for s in [1.5, 2.0, 3.0, 4.0]:
    r = rep[(rep.h == 'quarterly') & (rep.scale == s)]
    lines.append(' & '.join([f'Quarterly, $\\omega\\times{s:g}$', '--', ms(r.gap_mad), ms(r.gap_sd_exact),
                             f'{r.turnover.mean():.1f} ({r.turnover.std():.1f})', '', '', '']) + '\\\\')
lines += ['\\bottomrule', '\\end{tabular}', '']
write('tab_portfolio.tex', '\n'.join(lines))

# ---------- convergence
if os.path.exists(os.path.join(RES, 'rev_portfolio_convergence.csv')):
    cv = rd('rev_portfolio_convergence.csv')
    lines = ['\\begin{tabular}{r' + 'cccc' * 2 + '}', '\\toprule',
             ' & \\multicolumn{4}{c}{Quarterly, observed $\\omega$} & \\multicolumn{4}{c}{Quarterly, $\\omega\\times4$}\\\\',
             '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
             '$S$ & Distance & Excess MAD & MAD gap & SD gap & Distance & Excess MAD & MAD gap & SD gap\\\\', '\\midrule']
    for S in sorted(cv.S.unique()):
        row = [f'{S:,}'.replace(',', '\\,')]
        for sc in [1.0, 4.0]:
            d = cv[(cv.S == S) & (cv.scale == sc)]
            row += [f'{d.dist_ref.mean():.2f} ({d.dist_ref.std():.2f})', f'{d.excess_mad.mean():.4f}',
                    f'{d.gap_mad.mean():.3f} ({d.gap_mad.std():.3f})', f'{d.gap_sd_exact.mean():.3f}']
        lines.append(' & '.join(row) + '\\\\')
    ref = [cv[cv.scale == sc].gap_mad_ref.iloc[0] for sc in [1.0, 4.0]]
    lines.append('\\midrule')
    lines.append(f'Reference & 0 & 0 & {ref[0]:.3f} & & 0 & 0 & {ref[1]:.3f} & \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '']
    write('tab_conv.tex', '\n'.join(lines))

# ---------- r(w) diagnostics
if os.path.exists(os.path.join(RES, 'rev_rw_diagnostics.csv')):
    dg = rd('rev_rw_diagnostics.csv')
    lines = ['\\begin{tabular}{lcccccccccc}', '\\toprule',
             'Model & $\\SD(w_V)$ & $r(w_V)$ & Range of $r$ (\\%) & $\\mu$ & $\\rho$ & $L_\\rho$ & '
             '\\multicolumn{2}{c}{Bound (\\%)} & \\multicolumn{2}{c}{Observed}\\\\',
             '\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}',
             ' & & & & & & & MAD gap & SD gap & $\\|w_M-w_V\\|$ & SD gap (\\%)\\\\', '\\midrule']
    for _, r in dg.iterrows():
        lab = r.h.capitalize() + ('' if r.scale == 1 else f', $\\omega\\times{r.scale:g}$')
        sdb = 100 * (np.exp(min(2 * r.L_rho ** 2 / r.mu, np.log(1 + r.r_range_pct / 100))) - 1)
        lines.append(' & '.join([lab, f'{r.port_sd:.3f}', f'{r.r_wv:.4f}', f'{r.r_range_pct:.2f}', f'{r.mu:.3f}',
                                 f'{r.rho:.2f}', f'{r.L_rho:.3f}', f'{r.bound_madgap_pct:.2f}', f'{sdb:.2f}',
                                 f'{r.obs_dist:.4f}', f'{r.obs_sdgap_pct:.4f}']) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '']
    write('tab_rw.tex', '\n'.join(lines))

# ---------- calibration sensitivity
if os.path.exists(os.path.join(RES, 'rev_calibration_sensitivity.csv')):
    cs = rd('rev_calibration_sensitivity.csv')
    names = {'shrink': 'Baseline (shrunk shapes)', 'shrink_refit': '(i) Shrunk, margins refitted',
             'clip': '(ii) Likelihood shapes, $\\Psi$ repaired', 'half': '(iii) Shapes halved', 'lognormal': '(iv) No skewness'}
    lines = ['\\begin{tabular}{llccccc}', '\\toprule',
             'Horizon & Calibration & Shrink & Corr.\\ error & MAD gap & SD gap & Turnover\\\\', '\\midrule']
    for h in ['monthly', 'quarterly', 'annual']:
        for j, v in enumerate(names):
            r = cs[(cs.h == h) & (cs.variant == v)].iloc[0]
            lines.append(' & '.join([h.capitalize() if j == 0 else '', names[v], f'{r.shrink:.3f}',
                                     f'{r.max_corr_err_gross:.3f}', f'{r.gap_mad:.3f}', f'{r.gap_sd_exact:.3f}',
                                     f'{r.turnover:.1f}']) + '\\\\')
        if h != 'annual':
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}', '']
    write('tab_calib.tex', '\n'.join(lines))

# ---------- out of sample
if os.path.exists(os.path.join(RES, 'rev_oos.csv')):
    oo = rd('rev_oos.csv')
    lines = ['\\begin{tabular}{lllrcccccccc}', '\\toprule',
             ' & & & & \\multicolumn{2}{c}{SD (\\%)} & \\multicolumn{2}{c}{MAD (\\%)} & & & & \\\\',
             '\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}',
             'Horizon & Window & Method & $n$ & MV & MM & MV & MM & MAD gap [95\\% CI] & SD gap [95\\% CI] & Turnover\\\\',
             '\\midrule']
    prev = None
    for _, r in oo.iterrows():
        key = (r.h, r.window)
        if prev is not None and key != prev:
            lines.append('\\midrule')
        first = key != prev
        prev = key
        meth = ('Hist.' if r.method == 'hist' else 'Model') + ('' if r['sample'] == 'all' else ', excl.\\ 2008, 2020')
        lines.append(' & '.join([r.h.capitalize() if first else '', str(r.window) if first else '', meth, str(r.n_oos),
                                 f'{100 * r.sd_minvar:.2f}', f'{100 * r.sd_minmad:.2f}', f'{100 * r.mad_minvar:.2f}',
                                 f'{100 * r.mad_minmad:.2f}',
                                 f'${r.gap_mad:+.2f}$ $[{r.gap_mad_lo:+.2f}, {r.gap_mad_hi:+.2f}]$',
                                 f'${r.gap_sd:+.2f}$ $[{r.gap_sd_lo:+.2f}, {r.gap_sd_hi:+.2f}]$',
                                 f'{r.turnover_between:.1f}']) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '']
    write('tab_oos.tex', '\n'.join(lines))
print('tables written to', TAB)
