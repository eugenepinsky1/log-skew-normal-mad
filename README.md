# Log-skew-normal returns: mean absolute deviation, portfolios and robust estimation

Code and data for two companion papers by **Triparna Kundu and Eugene Pinsky** (Boston University):

| | Paper | Journal |
|---|---|---|
| **A** | *Log-Skew-Normal Returns and Downside Risk: Closed-Form Expected Shortfall and Backtests for Sector ETFs* | *Risks* (in preparation); updated code and data: [log-skew-normal-downside-risk](https://github.com/eugenepinsky1/log-skew-normal-downside-risk) |
| **B** | *Mean Absolute Deviation of the Log-Skew-Normal Distribution: Portfolios and Robust Estimation* | *Mathematics* (under revision, manuscript 4784760) |

Both papers model asset prices as log-skew-normal (log-returns are skew-normal) and use the same data.
Paper A derives the closed-form lower partial moment and expected shortfall and backtests them; paper B derives
the closed-form mean absolute deviation, studies the MAD/SD ratio and MAD- vs variance-optimal portfolios, and
develops quartile-MAD estimators.

## Revision of paper B (December 2026)

The revision adds the analyses requested by the reviewers. Run from inside `code/`; results go to `results/`.

| Script | Purpose | Output in paper B |
|---|---|---|
| `rev_portfolio.py` | dual LP for the minimum-MAD portfolio, Monte Carlo replications, r(w) diagnostics, calibration variants (library) | |
| `rev_oos.py` | rolling out-of-sample comparison of minimum-variance and minimum-MAD portfolios | `tab_oos` |
| `rev_boot.py iid 500 17 ../results/rev_boot_iid` | i.i.d. bootstrap with boundary diagnostics and delta intervals, 1-2 h | `tab_boundary`, `tab_qmadblock` |
| `rev_boot.py block 500 23 ../results/rev_boot_block` | moving-block bootstrap, 1-2 h | `tab_boundary`, `tab_qmadblock` |
| `rev_qmad.py` | Q-MAD/WQ-MAD in the angle parametrization theta = arctan(alpha) (library) | |
| `rev_qmad_extra.py ../results` | bound and k sensitivity, optimizer diagnostics, Jacobian grid, efficiency by k | `tab_jac`, `tab_effk` |
| `rev_jacobian_delta.py ../results` | Jacobian conditioning in the delta parametrization | `tab_jac` |
| `rev_precision.py ../results` | double precision versus 30-digit arithmetic over a broad grid | `tab_precision` |
| `rev_run_portfolio_checks.py ../results` | replications, convergence in the number of scenarios, r(w) diagnostics, calibration sensitivity | `tab_portfolio`, `tab_conv`, `tab_rw`, `tab_calib` |
| `make_rev_tables.py ../results ../tables` | writes all tables added or changed in the revision | |

`manuscript/` contains the LaTeX source of the revised paper B.

## Contents

```
code/      Python scripts (closed forms, fitting, tests, backtests, portfolios, tables, figures)
data/      daily sector-ETF prices and monthly Fama-French industry returns (see data/README.md)
results/   cached output of the scripts (CSV, JSON, NPY), so tables can be rebuilt without rerunning everything
tables/    LaTeX tables exactly as they appear in the papers (generated, do not edit)
figures/   figures exactly as they appear in the papers (generated)
```

## Requirements

Python 3.10 or later.

```
pip install -r requirements.txt
```

`arch` is needed only for the GARCH analyses and benchmarks of paper A, and `mpmath` only for the
high-precision check `band_mp.py` of paper B.

## Quick check

Run every script from inside `code/`.

```
cd code
python3 verify_formulas.py      # all closed forms vs quadrature and Monte Carlo (about 1 min)
python3 make_tables.py && python3 make_qmad_tables.py && python3 make_risk_tables.py && python3 make_extra_tables.py
```

The second line rebuilds every table in `tables/` from the cached `results/`; the output is identical to the
tables in the papers.

## Full reproduction

The scripts marked with a time are slow. `[B]` is the number of bootstrap replications used in the papers.

### Shared

| Script | Purpose |
|---|---|
| `lsn.py` | closed forms: moments, partial expectation, MAD, MAD/SD ratio |
| `load.py` | loads the data and builds non-overlapping log-returns by horizon |
| `fitting.py` | maximum-likelihood fits, likelihood-ratio tests of alpha = 0, parametric bootstrap |
| `verify_formulas.py` | checks every closed form against quadrature and Monte Carlo |
| `fit_horizons.py 2000` | tests of log-normality by horizon, about 15 min → `results/lsn_results.csv` |
| `robust.py` | the same tests without 2008 and 2020 |
| `make_tables.py` | horizon, fund, robustness and band tables |
| `figs.py` | skewness and band figures |

### Paper A (*Risks*): downside risk

The current version of paper A, with the ETF sample extended to 31 December 2026, has its own repository:
<https://github.com/eugenepinsky1/log-skew-normal-downside-risk>. The scripts below reproduce the earlier 1998-2025 version.

| Script | Purpose | Output in paper A |
|---|---|---|
| `es_insample.py` | in-sample 5% expected shortfall | `tab_es` |
| `backtest.py fit` | rolling VaR/ES backtest, about 15 min | `tab_backtest` |
| `joint_test.py 1000` | joint test of log-normality across funds | `tab_joint` |
| `garch_cp.py 500` | tests on GARCH-standardized returns (needs `arch`) | `tab_joint` |
| `backtest_ext.py garch` | block-bootstrap and GARCH-filtered backtests | `tab_backtest_ext` |
| `portfolio.py` | multivariate model and portfolio ES, about 10 min | `tab_portes` |
| `portes_univariate.py` | closed-form ES of a univariate fit to portfolio returns | `tab_portes` |
| `portfolio_oos.py` | out-of-sample portfolio VaR/ES | `tab_portoos` |
| `second_universe.py 2000` | Fama-French industries, 1926-2020 | `tab_ff5`, `tab_ff5bt` |
| `benchmarks.py etf` / `ff5` | historical simulation, Cornish-Fisher, skew-t, GARCH; 30 / 60 min | `tab_bench_025`, `tab_bench_050`, `fig_bench` |
| `bench_eval.py etf` / `ff5` | exceedances, Z2, FZ0 loss, bootstrap tests | same |
| `make_risk_tables.py`, `make_extra_tables.py` | write the tables | |
| `figs_extra.py` | fitted tails, in-sample ES, VaR forecasts, benchmarks | `fig_tail`, `fig_es`, `fig_var_ts`, `fig_bench` |

Tables used by paper A: `tab_horizons`, `tab_funds`, `tab_robust`, `tab_joint`, `tab_es`, `tab_backtest`,
`tab_backtest_ext`, `tab_portes`, `tab_portoos`, `tab_ff5`, `tab_ff5bt`, `tab_bench_025`, `tab_bench_050`.
Figures: `fig_skew`, `fig_tail`, `fig_es`, `fig_var_ts`, `fig_bench`.

### Paper B (*Mathematics*): mean absolute deviation

| Script | Purpose | Output in paper B |
|---|---|---|
| `band.py` | MAD/SD range over the shape, by volatility | `tab_band`, `fig_band` |
| `band_mp.py` | 40-digit check of the band for large volatility (needs `mpmath`) | |
| `theory_checks.py` | first-order term, band shape, Owen-T identities | |
| `qmad_lsn.py`, `qmad_fast.py` | quartile-MAD and winsorized estimators | |
| `fit_qmad_etf.py` | Q-MAD and ML fits by fund and horizon, 30-60 min | `tab_qmad`, `tab_qmad_excl` |
| `qmad_asym.py`, `qmad_asym_check.py` | asymptotic covariance and efficiency, simulation check | `tab_qmadeff` |
| `qmad_eff_curve.py` | efficiency over the shape | `fig_eff` |
| `qmad_boot.py 500` | bootstrap intervals, 1-2 h | `tab_qmadboot`, `fig_qmadci` |
| `portfolio.py` | MAD- vs variance-optimal portfolios, about 10 min | `tab_portfolio` |
| `make_qmad_tables.py`, `make_extra_tables.py`, `make_risk_tables.py` | write the tables | |
| `figs_extra.py qmadci eff` | figures | `fig_qmadci`, `fig_eff` |

Tables used by paper B: `tab_band`, `tab_qmad`, `tab_qmad_excl`, `tab_qmadeff`, `tab_qmadboot`, `tab_portfolio`, and, from the revision, `tab_jac`, `tab_effk`, `tab_boundary`, `tab_calib`, `tab_conv`, `tab_rw`, `tab_oos`, `tab_qmadblock`, `tab_precision`.
Figures: `fig_band`, `fig_eff`, `fig_qmadci`.

### Everything, in order

```
cd code
python3 verify_formulas.py; python3 theory_checks.py; python3 band.py; python3 band_mp.py
python3 fit_horizons.py 2000; python3 robust.py; python3 make_tables.py; python3 figs.py
python3 fit_qmad_etf.py && python3 make_qmad_tables.py
python3 es_insample.py && python3 backtest.py fit && python3 portfolio.py && python3 portes_univariate.py && python3 make_risk_tables.py
python3 qmad_asym.py; python3 qmad_asym_check.py; python3 qmad_boot.py 500
python3 joint_test.py 1000; python3 garch_cp.py 500; python3 backtest_ext.py garch
python3 portfolio_oos.py; python3 second_universe.py 2000
python3 benchmarks.py etf; python3 benchmarks.py ff5; python3 bench_eval.py etf; python3 bench_eval.py ff5
python3 qmad_eff_curve.py; python3 make_extra_tables.py; python3 figs_extra.py
```

Bootstrap and simulation results depend on random seeds set in the scripts; rerunning reproduces the papers'
numbers up to Monte Carlo error.

## Citation

If you use this code or data, please cite the papers (see `CITATION.cff`).

## License

Code: MIT License (see `LICENSE`). Data: see `data/README.md` for sources and terms.
