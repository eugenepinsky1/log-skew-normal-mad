"""Tables for the additions: Q-MAD efficiency, joint/GARCH/CP robustness, backtest extensions,
OOS portfolio ES, Q-MAD bootstrap, second universe. Each part runs only if its results exist."""
import os
import numpy as np, pandas as pd
R = lambda f: os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', f)
T = lambda f: os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tables', f)
ex = lambda f: os.path.exists(R(f))
f3 = lambda p: '$<0.001$' if p < 0.001 else f'{p:.3f}'

if ex('qmad_asym.csv'):
    d = pd.read_csv(R('qmad_asym.csv')); d = d[d.w == 0.08]
    L = [r'\begin{tabular}{rcccccc}', r'\toprule',
         r' & \multicolumn{3}{c}{Q-MAD} & \multicolumn{3}{c}{WQ-MAD ($k=1.5$)}\\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'$\alpha$ & $\xi$ & $\omega$ & $\alpha$ & $\xi$ & $\omega$ & $\alpha$\\', r'\midrule']
    for a, g in d.groupby('a', sort=False):
        g = g.set_index('par')
        L.append(f"${a:g}$ & " + ' & '.join(f"{g.loc[p, 'eff_qmad']:.2f}" for p in ['xi', 'w', 'a']) + ' & '
                 + ' & '.join(f"{g.loc[p, 'eff_wqmad']:.2f}" for p in ['xi', 'w', 'a']) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']; open(T('tab_qmadeff.tex'), 'w').write('\n'.join(L) + '\n')

if ex('joint_test.csv') and ex('garch_tests.csv') and ex('cp_ci.csv'):
    j = pd.read_csv(R('joint_test.csv')).set_index('h'); c = pd.read_csv(R('cp_ci.csv'))
    L = [r'\begin{tabular}{lcccccc}', r'\toprule',
         r' & \multicolumn{3}{c}{Joint test (ten funds)} & \multicolumn{3}{c}{CP skewness $\hat\gamma_1$}\\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Horizon & Rejections & 95\% null quantile & $p$ (sum of LR) & Median & Wald CI excl.\ 0 & Bootstrap CI excl.\ 0\\', r'\midrule']
    for h in ['weekly', 'monthly', 'quarterly', 'annual']:
        if h not in j.index: continue
        r = j.loc[h]; cc = c[c.h == h]
        cp = (f"${cc.gamma_cp.median():+.2f}$ & {(cc.wald_hi < 0).sum()}/10 & {(cc.boot_hi < 0).sum()}/10" if len(cc) else '-- & -- & --')
        L.append(f"{h.capitalize()} & {int(r.K)}/10 & {r.null_q95_K:.0f} & {f3(r.p_S)} & {cp}" + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']; open(T('tab_joint.tex'), 'w').write('\n'.join(L) + '\n')

if ex('backtest_ext.csv'):
    b = pd.read_csv(R('backtest_ext.csv'))
    L = [r'\begin{tabular}{llccccccc}', r'\toprule',
         r'Forecasts & Level & Model & Exc.\ (\%) & $p_{\rm block}$ & $Z_2$ & $p_{\rm block}$ & $p_{\rm diff}(Z_2)$ & CC rej.\\', r'\midrule']
    for (s, h), g in b.groupby(['set', 'h'], sort=False):
        lab = ('Unconditional' if s == 'unconditional' else 'GARCH') + f", {h}"
        for _, r in g.iterrows():
            L.append(f"{lab if r.model == 'ln' and r.p == g.p.max() else ''} & {100 * r.p:g}\\% & {r.model.upper()} & {100 * r.rate:.1f} & "
                     f"{r.p_cov_block:.3f} & ${r.z2:+.2f}$ & {r.p_z2_block:.3f} & "
                     f"{f3(r.p_z2_diff) if r.model == 'ln' else ''} & {int(r.cc_rej)}/10" + r'\\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'; L.append(r'\end{tabular}'); open(T('tab_backtest_ext.tex'), 'w').write('\n'.join(L) + '\n')

if ex('portfolio_oos.csv'):
    d = pd.read_csv(R('portfolio_oos.csv'))
    L = [r'\begin{tabular}{llcccccc}', r'\toprule',
         r'Portfolio & Horizon & Level & Model & Exc.\ (\%) & $p_{\rm Kupiec}$ & Mean ES & $Z_2$ ($p$)\\', r'\midrule']
    for (pf, h), g in d.groupby(['pf', 'h'], sort=False):
        for _, r in g.iterrows():
            L.append(f"{pf if r.model == 'ln' and r.p == g.p.max() else ''} & {h if r.model == 'ln' and r.p == g.p.max() else ''} & {100 * r.p:g}\\% & {r.model.upper()} & "
                     f"{100 * r.rate:.1f} & {f3(r.kupiec_p)} & ${100 * r.mean_es:.1f}$ & ${r.z2:+.2f}$ ({f3(r.z2_p)})" + r'\\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'; L.append(r'\end{tabular}'); open(T('tab_portoos.tex'), 'w').write('\n'.join(L) + '\n')

if ex('qmad_boot.csv'):
    d = pd.read_csv(R('qmad_boot.csv'))
    L = [r'\begin{tabular}{llcccccc}', r'\toprule',
         r' & & ML & \multicolumn{2}{c}{Q-MAD} & \multicolumn{2}{c}{WQ-MAD} & MAD fit/sample\\',
         r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'Horizon & Fund & $\hat\alpha$ & $\hat\alpha$ [95\% CI] & $\hat\omega$ & $\hat\alpha$ [95\% CI] & $\hat\omega$ & Q / WQ / ML\\', r'\midrule']
    for h, g in d.groupby('h', sort=False):
        for _, r in g.iterrows():
            L.append(f"{h.capitalize() if r.tk == g.tk.iloc[0] else ''} & {r.tk} & ${r.a_ml:+.2f}$ & ${r.a_q:+.2f}$ [${r.q_lo:+.1f}, {r.q_hi:+.1f}$] & {r.w_q:.3f} & "
                     f"${r.a_w:+.2f}$ [${r.w_lo:+.1f}, {r.w_hi:+.1f}$] & {r.w_w:.3f} & "
                     f"{r.mad_fit_q / r.mad_sample:.3f} / {r.mad_fit_w / r.mad_sample:.3f} / {r.mad_fit_ml / r.mad_sample:.3f}" + r'\\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'; L.append(r'\end{tabular}'); open(T('tab_qmadboot.tex'), 'w').write('\n'.join(L) + '\n')

if ex('ff5_tests.csv') and ex('ff5_backtest.csv'):
    t = pd.read_csv(R('ff5_tests.csv')); b = pd.read_csv(R('ff5_backtest.csv'))
    L = [r'\begin{tabular}{lcccccccc}', r'\toprule',
         r' & & \multicolumn{3}{c}{Median skewness} & & & \multicolumn{2}{c}{Median ES ratio}\\',
         r'\cmidrule(lr){3-5}\cmidrule(lr){8-9}',
         r'Horizon & $n$ & Log & Simple & Log-normal & Rej.\ ($\chi^2_1$) & Rej.\ (boot.) & LN & LSN\\', r'\midrule']
    for h, g in t.groupby('h', sort=False):
        L.append(f"{h.capitalize()} & {g.n.iloc[0]} & ${g.skew_log.median():+.2f}$ & ${g.skew_simple.median():+.2f}$ & ${g.ln_implied.median():+.2f}$ & "
                 f"{(g.p_chi2 < .05).sum()}/5 & {(g.p_boot < .05).sum()}/5 & {(g.es_ln / g.es_emp).median():.2f} & {(g.es_lsn / g.es_emp).median():.2f}" + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']; open(T('tab_ff5.tex'), 'w').write('\n'.join(L) + '\n')
    L = [r'\begin{tabular}{llccccccc}', r'\toprule',
         r'Horizon & Level & Model & Exc.\ (\%) & $p_{\rm Kupiec}$ & $p_{\rm block}$ & $Z_2$ & $p_{\rm block}$ & $p_{\rm diff}(Z_2)$\\', r'\midrule']
    for h, g in b.groupby('h', sort=False):
        for _, r in g.iterrows():
            L.append(f"{h.capitalize() + f' ({r.n})' if r.model == 'ln' and r.p == g.p.max() else ''} & {100 * r.p:g}\\% & {r.model.upper()} & {100 * r.rate:.1f} & {f3(r.kupiec_iid)} & "
                     f"{r.p_cov_block:.3f} & ${r.z2:+.2f}$ & {r.p_z2_block:.3f} & {f3(r.p_z2_diff) if r.model == 'ln' else ''}" + r'\\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'; L.append(r'\end{tabular}'); open(T('tab_ff5bt.tex'), 'w').write('\n'.join(L) + '\n')
print('ok')

if ex('bench_etf_eval.csv') and ex('bench_ff5_eval.csv'):
    order = ['LN', 'LSN', 'HS', 'CF', 'ST', 'GARCH-N', 'GARCH-SN', 'GARCH-ST']
    blocks = [('etf', 'monthly', 'ETF, monthly'), ('etf', 'quarterly', 'ETF, quarterly'),
              ('ff5', 'monthly', 'Industries, monthly'), ('ff5', 'quarterly', 'Industries, quarterly')]
    E = {u: pd.read_csv(R(f'bench_{u}_eval.csv')) for u in ['etf', 'ff5']}
    for p in [0.025, 0.05]:
        L = [r'\begin{tabular}{l' + 'ccc' * 4 + '}', r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{lab}}}' for _, _, lab in blocks) + r'\\',
             ''.join(rf'\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(4)),
             'Model' + r' & Exc. & $Z_2$ & $\Delta$FZ0 ($p$)' * 4 + r'\\', r'\midrule']
        for m in order:
            cells = []
            for u, h, _ in blocks:
                e = E[u]; r = e[(e.h == h) & (e.p == p) & (e.model == m)]
                if len(r) == 0: cells.append('& -- & -- & --'); continue
                r = r.iloc[0]
                dl = '0' if m == 'LSN' else f"${r.d_fz0:+.3f}$ ({f3(r.p_vs_lsn)})"
                cells.append(f"& {100 * r.rate:.1f} & ${r.z2:+.2f}$ & {dl}")
            L.append(m + ' ' + ' '.join(cells) + r'\\')
        L += [r'\bottomrule', r'\end{tabular}']
        open(T(f"tab_bench_{int(p * 1000):03d}.tex"), 'w').write('\n'.join(L) + '\n')
