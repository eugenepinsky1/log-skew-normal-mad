"""Download daily dividend-adjusted closes for the sector ETFs and SPY in the format used by code/load.py.

Usage (from data/):  python3 download_etf_prices.py
Requires: pip install yfinance pandas
"""
import yfinance as yf

TICKERS = ['XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLU', 'XLV', 'XLY', 'SPY']
START, END = '1997-01-01', '2025-12-31'

for t in TICKERS:
    df = yf.download(t, start=START, end=END, auto_adjust=True, progress=False)
    out = df[['Close', 'Volume']].copy()
    out['Return'] = out['Close'].pct_change().fillna(0.0)
    # yfinance writes a second header row with the ticker, which code/load.py skips.
    out.to_csv(f'{t}.csv', index_label='Date')
    print(t, len(out), 'rows')
