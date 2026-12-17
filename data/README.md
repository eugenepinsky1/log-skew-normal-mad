# Data

## Sector ETFs (daily)

`XLB.csv`, `XLE.csv`, `XLF.csv`, `XLI.csv`, `XLK.csv`, `XLP.csv`, `XLU.csv`, `XLV.csv`, `XLY.csv`, `SPY.csv`:
daily dividend-adjusted closing prices, trading volume and daily simple returns of the nine Select Sector SPDR
ETFs and the SPDR S&P 500 ETF, from 22 December 1998 (SPY from January 1997) to 30 December 2025.

Format: a header row `Date,Close,Volume,Return`, a second row repeating the ticker (skipped by `code/load.py`),
then one row per trading day.

Source: publicly available market data (Yahoo Finance). The prices are provided for reproducibility only.
To download them yourself instead, run `python3 download_etf_prices.py` (needs `yfinance`); adjusted prices from
the provider may differ slightly from these files after later dividend adjustments.

## Fama-French industries (monthly)

`FF5_industries_vw_monthly.csv`: monthly returns, in percent, of the five value-weighted U.S. industry portfolios
(Consumer, Manufacturing, High-Tech, Health, Other), July 1926 to February 2020.

Source: Kenneth R. French Data Library,
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html (file "5 Industry Portfolios").
Please cite the library if you use these data.
