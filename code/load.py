"""Load daily ETF closes (dividend-adjusted) and build non-overlapping log returns."""
import os
import numpy as np
import pandas as pd

TICKERS = ['XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLU', 'XLV', 'XLY', 'SPY']
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
RULES = {'daily': None, 'weekly': 'W-FRI', 'monthly': 'ME', 'quarterly': 'QE', 'annual': 'YE'}


def prices():
    cols = {t: pd.read_csv(os.path.join(DATA, f'{t}.csv'), skiprows=[1], parse_dates=['Date'])
               .set_index('Date')['Close'] for t in TICKERS}
    return pd.DataFrame(cols).dropna()


def log_returns(h, exclude_years=()):
    L = np.log(prices())
    rule = RULES[h]
    X = (L if rule is None else L.resample(rule).last()).diff().dropna()
    if h == 'annual':
        X = X[X.index.year <= 2025]          # complete calendar years only
    if exclude_years:
        X = X[~X.index.year.isin(exclude_years)]
    return X
