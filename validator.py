"""
backtest-validator — the "don't fool yourself" toolkit from The Quant Papers.

Implements the three safeguards the papers insist on before you trust any
backtest:

1. Deflated Sharpe Ratio  (Bailey & Lopez de Prado) — corrects the Sharpe for
   how many strategies you TRIED to find it.
2. Probability of Backtest Overfitting / PBO  (Bailey, Borwein, Lopez de Prado,
   Zhu) — the chance your best in-sample config is not the best out-of-sample.
3. Multiple-testing t-stat hurdle  (Harvey, Liu & Zhu) — how high a t-stat must
   clear once you've tested many factors.

No external dependencies (numpy + scipy only).
"""
import math
from itertools import combinations

import numpy as np


def _norm_cdf(x):
    """Standard normal CDF via math.erf (stdlib, no scipy)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p):
    """Standard normal inverse-CDF (Acklam's approximation, ~1e-9 accurate)."""
    if p <= 0.0:
        return -10.0
    if p >= 1.0:
        return 10.0
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low, p_high = 0.02425, 0.97575
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
           ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)


# --------------------------------------------------------------------------- #
# 1. Sharpe
# --------------------------------------------------------------------------- #
def annualized_sharpe(returns, periods_per_year=365):
    """Sharpe ratio annualized from a series of per-period returns."""
    r = np.asarray(returns, dtype=float)
    if r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * math.sqrt(periods_per_year))


def sharpe_t_stat(returns, periods_per_year=365):
    """The t-statistic of a Sharpe ratio (Sharpe * sqrt(n_obs))."""
    r = np.asarray(returns, dtype=float)
    sr = r.mean() / r.std(ddof=1) if r.std(ddof=1) else 0.0
    return float(sr * math.sqrt(len(r)))


# --------------------------------------------------------------------------- #
# 2. Deflated Sharpe Ratio
# --------------------------------------------------------------------------- #
def expected_max_sharpe(n_trials, n_obs):
    """E[max SR] under `n_trials` independent trials.

    Uses the standard result: the expected maximum of N i.i.d. standard
    normals grows like sqrt(2 ln N) (plus smaller correction terms). This is
    the single-trial expectation of the Sharpe distribution; we scale the
    standardized Sharpe by sqrt(n_obs - 1).
    """
    n = max(1, n_trials)
    # Expected maximum of N standard normals (leading-order + refinements).
    ln_n = math.log(n)
    e_max = math.sqrt(2 * ln_n) - (math.log(ln_n) + math.log(4 * math.pi)) / (2 * math.sqrt(2 * ln_n))
    e_max = max(e_max, 0.0)
    # Scale to Sharpe units (the standardized Sharpe is ~ N(0, 1/(n_obs-1))).
    return e_max / math.sqrt(max(1, n_obs - 1))


def deflated_sharpe(sr_observed, n_obs, n_trials, sr_benchmark=0.0, skew=0.0, kurt=3.0):
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado).

    Returns the probability that the observed Sharpe exceeds the expected
    maximum Sharpe across all trials — i.e. how likely it is to be REAL,
    not a product of selection bias.
    """
    # Non-normality correction (Bailey & Lopez de Prado 2014, eq. 14-ish).
    sr = sr_observed - sr_benchmark
    denom = math.sqrt(1 - skew * sr + ((kurt - 1) / 4.0) * sr ** 2)
    if denom == 0:
        return 0.0
    sr_std = (sr * math.sqrt(n_obs - 1)) / denom
    e_max = expected_max_sharpe(n_trials, n_obs)
    # DSR = P[true SR > expected max SR] = Phi(Z_obs - E[max Z]).
    return float(_norm_cdf(sr_std - e_max * math.sqrt(n_obs - 1)))


# --------------------------------------------------------------------------- #
# 3. Probability of Backtest Overfitting (CSCV)
# --------------------------------------------------------------------------- #
def pbo(returns_matrix, n_blocks=16):
    """Probability of Backtest Overfitting via CSCV.

    `returns_matrix` is (T, S): T observations x S strategy configurations.
    Splits the sample into `n_blocks` contiguous blocks, then forms every
    combination of half the blocks as in-sample and the rest out-of-sample.
    PBO = fraction of splits where the best in-sample config ranks below the
    median out-of-sample.
    """
    M = np.asarray(returns_matrix, dtype=float)
    T, S = M.shape
    if T < n_blocks or S < 2:
        return 0.0

    # Reshape into blocks (drop remainder rows so blocks are equal size).
    block_size = T // n_blocks
    M = M[: block_size * n_blocks]
    blocks = M.reshape(n_blocks, block_size, S).sum(axis=1)  # (n_blocks, S) block PnL

    half = n_blocks // 2
    idx = list(range(n_blocks))
    splits = list(combinations(idx, half))

    overfit_count = 0
    n_splits = 0
    for is_blocks in splits:
        is_mask = np.zeros(n_blocks, dtype=bool)
        is_mask[list(is_blocks)] = True
        is_pnl = blocks[is_mask].sum(axis=0)          # (S,) in-sample PnL
        oos_pnl = blocks[~is_mask].sum(axis=0)        # (S,) out-of-sample PnL

        best_is = int(np.argmax(is_pnl))
        # Rank of best-in-sample config out-of-sample (0 = worst).
        oos_rank = (oos_pnl < oos_pnl[best_is]).sum()
        # PBO: best IS config ranks below the OOS median.
        if oos_rank < S / 2.0:
            overfit_count += 1
        n_splits += 1

    return float(overfit_count / n_splits) if n_splits else 0.0


# --------------------------------------------------------------------------- #
# 4. Multiple-testing t-stat hurdle
# --------------------------------------------------------------------------- #
def multiple_testing_tstat(n_tests, alpha=0.05):
    """The t-stat hurdle for a single factor given `n_tests` total trials.

    Bonferroni-style: the critical value is the standard normal quantile at
    alpha / (2 * n_tests). Harvey-Liu-Zhu argue a baseline of ~3.0 for one
    factor; this returns the stricter value as the search space grows.
    """
    n = max(1, n_tests)
    p = alpha / (2.0 * n)
    return float(_norm_ppf(1.0 - p))


if __name__ == "__main__":
    # Self-test: a real signal vs pure noise.
    rng = np.random.default_rng(42)
    n = 1000

    # A real (weak) edge: positive drift.
    real = rng.normal(0.0004, 0.01, n)
    # Noise: zero drift.
    noise = rng.normal(0.0, 0.01, n)

    sr_real = annualized_sharpe(real)
    sr_noise = annualized_sharpe(noise)

    print(f"Real-edge Sharpe : {sr_real:.3f}  (deflated @ 100 trials: {deflated_sharpe(sr_real, n, 100):.3f})")
    print(f"Noise Sharpe     : {sr_noise:.3f}  (deflated @ 100 trials: {deflated_sharpe(sr_noise, n, 100):.3f})")
    print(f"t-stat hurdle for 100 tests: {multiple_testing_tstat(100):.2f}")
