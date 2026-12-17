"""Write tables/tab_qmad.tex and tables/tab_qmad_excl.tex from results/qmad_lsn.csv."""
import os
import pandas as pd
from load import TICKERS

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, '..', 'results', 'qmad_lsn.csv'))


def fmt(a):
    if abs(a) >= 49.9:
        return r'$%s50^{\dagger}$' % ('-' if a < 0 else '+')
    return f'${a:.2f}$'


def table(excl):
    s = d[d.excl == excl]
    L = [r'\begin{tabular}{lcccccc}', r'\toprule',
         r' & \multicolumn{2}{c}{Weekly} & \multicolumn{2}{c}{Monthly} & \multicolumn{2}{c}{Quarterly}\\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'Fund & ML & Q-MAD & ML & Q-MAD & ML & Q-MAD\\', r'\midrule']
    for tk in TICKERS:
        row = [tk]
        for h in ['weekly', 'monthly', 'quarterly']:
            r = s[(s.h == h) & (s.tk == tk)].iloc[0]
            row += [fmt(r.a_ml), fmt(r.a_qmad)]
        L.append(' & '.join(row) + r'\\')
    L.append(r'\midrule')
    row = [r'Negative']
    for h in ['weekly', 'monthly', 'quarterly']:
        t = s[s.h == h]
        row += [f'{(t.a_ml < 0).sum()}/10', f'{(t.a_qmad < 0).sum()}/10']
    L.append(' & '.join(row) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


os.makedirs(os.path.join(HERE, '..', 'tables'), exist_ok=True)
open(os.path.join(HERE, '..', 'tables', 'tab_qmad.tex'), 'w').write(table(False))
open(os.path.join(HERE, '..', 'tables', 'tab_qmad_excl.tex'), 'w').write(table(True))
print(table(False)); print(table(True))
