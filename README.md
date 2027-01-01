# backtest-validator

The "don't fool yourself" toolkit from The Quant Papers. Before you trust *any*
backtest, run it through these three checks — they exist precisely because a
searched strategy's backtest is optimistic.

## What it implements

| Function | Paper | What it answers |
|---|---|---|
| `annualized_sharpe` | — | Base Sharpe (annualized) |
| `deflated_sharpe` | Bailey & López de Prado (2014) | "Is this Sharpe real, or just the best of N trials I ran?" |
| `pbo` | Bailey, Borwein, López de Prado & Zhu (2015) | "Will the best in-sample config still win out-of-sample?" |
| `multiple_testing_tstat` | Harvey, Liu & Zhu (2016) | "How high must my t-stat be once I've tested N factors?" |

## Usage

```python
from validator import annualized_sharpe, deflated_sharpe, pbo, multiple_testing_tstat

sr = annualized_sharpe(returns, periods_per_year=365)
dsr = deflated_sharpe(sr, n_obs=len(returns), n_trials=50, skew=..., kurt=...)
overfit = pbo(returns_matrix, n_blocks=16)          # returns_matrix is (T, S)
hurdle = multiple_testing_tstat(n_tests=100)
```

## How to read the numbers

- **DSR** near 1.0 → the edge survives the "you tried 50 things" correction. Near 0 → likely noise from selection.
- **PBO** near 1.0 → your parameter tuning overfits; near 0 → robust to the search.
- **t-stat hurdle** — a single factor needs ~3.0 (not the naive 2.0); the more you test, the higher the bar.

## Run the self-test

```bash
python3 validator.py
```
