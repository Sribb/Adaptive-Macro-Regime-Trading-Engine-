"""
Statistical Validation Module
Permutation tests, bootstrap CIs, factor decomposition, Monte Carlo.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import logging
from typing import Tuple, Dict

logger = logging.getLogger(__name__)


def permutation_test(
    pos: np.ndarray,
    risk_ret: np.ndarray,
    safe_ret: np.ndarray,
    actual_sharpe: float,
    n_perms: int = 1000,
    seed: int = 42,
) -> Tuple[float, np.ndarray]:
    """
    Test if strategy Sharpe is statistically significant via signal permutation.

    Args:
        pos: Position array (0 or 1)
        risk_ret: Risky asset returns
        safe_ret: Safe asset returns
        actual_sharpe: Observed Sharpe ratio
        n_perms: Number of permutations
        seed: Random seed for reproducibility

    Returns:
        p_value: Fraction of permuted Sharpes >= actual
        perm_sharpes: Array of permuted Sharpe ratios
    """
    rng = np.random.RandomState(seed)
    perm_sharpes = np.empty(n_perms)

    for i in range(n_perms):
        shuffled_pos = rng.permutation(pos)
        perm_ret = np.where(shuffled_pos == 1, risk_ret, safe_ret)
        s = pd.Series(perm_ret)
        mean_d, std_d = s.mean(), s.std()
        perm_sharpes[i] = (mean_d / std_d) * np.sqrt(252) if std_d > 0 else 0.0

    p_value = (perm_sharpes >= actual_sharpe).mean()
    logger.info(f"Permutation test: p={p_value:.4f} ({n_perms} permutations)")
    return p_value, perm_sharpes


def bootstrap_alpha_ci(
    strategy_returns: pd.Series,
    market_returns: pd.Series,
    n_boot: int = 500,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Bootstrap confidence interval for OLS alpha using block bootstrap
    to preserve time-series structure.

    Args:
        strategy_returns: Strategy net returns
        market_returns: Benchmark returns
        n_boot: Number of bootstrap samples
        ci_level: Confidence interval width
        seed: Random seed

    Returns:
        dict with alpha, beta, r_squared, p_alpha, ci_low, ci_high
    """
    Y = strategy_returns.dropna()
    X_reg = sm.add_constant(market_returns.reindex(Y.index).dropna())
    # Align after reindex
    common_idx = Y.index.intersection(X_reg.index)
    Y = Y.loc[common_idx]
    X_reg = X_reg.loc[common_idx]

    model = sm.OLS(Y, X_reg).fit()
    alpha = model.params['const'] * 252
    beta = model.params.iloc[1] if len(model.params) > 1 else 0.0
    r_squared = model.rsquared
    p_alpha = model.pvalues['const']

    # Block bootstrap (block size = 21 trading days ≈ 1 month)
    rng = np.random.RandomState(seed)
    block_size = 21
    n = len(Y)
    n_blocks = max(1, n // block_size)
    alpha_samples = []

    for _ in range(n_boot):
        # Sample block start indices
        block_starts = rng.randint(0, n - block_size + 1, size=n_blocks)
        indices = np.concatenate([np.arange(s, min(s + block_size, n)) for s in block_starts])
        indices = indices[:n]  # Trim to original length

        Y_boot = Y.iloc[indices].reset_index(drop=True)
        X_boot = X_reg.iloc[indices].reset_index(drop=True)

        try:
            m = sm.OLS(Y_boot, X_boot).fit()
            alpha_samples.append(m.params['const'] * 252)
        except Exception:
            continue

    tail = (1 - ci_level) / 2
    ci_low = np.percentile(alpha_samples, tail * 100) if alpha_samples else alpha
    ci_high = np.percentile(alpha_samples, (1 - tail) * 100) if alpha_samples else alpha

    return {
        'alpha': alpha,
        'beta': beta,
        'r_squared': r_squared,
        'p_alpha': p_alpha,
        'ci_low': ci_low,
        'ci_high': ci_high,
    }


def monte_carlo_simulation(
    returns: np.ndarray,
    n_sims: int = 500,
    benchmark_final: float = 1.0,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Bootstrap Monte Carlo simulation for robustness analysis.

    Args:
        returns: Array of daily strategy returns
        n_sims: Number of simulations
        benchmark_final: Benchmark final equity value
        seed: Random seed

    Returns:
        dict with p5, p50, p95, prob_beat, prob_severe_dd, sims_cum
    """
    rng = np.random.RandomState(seed)
    sims = rng.choice(returns, size=(n_sims, len(returns)), replace=True)
    sims_cum = np.cumprod(1 + sims, axis=1)

    p5 = np.percentile(sims_cum, 5, axis=0)
    p50 = np.percentile(sims_cum, 50, axis=0)
    p95 = np.percentile(sims_cum, 95, axis=0)

    prob_beat = (sims_cum[:, -1] > benchmark_final).mean() * 100

    # Probability of >40% drawdown
    running_max = np.maximum.accumulate(sims_cum, axis=1)
    drawdowns = sims_cum / running_max - 1
    prob_severe_dd = (drawdowns.min(axis=1) < -0.40).mean() * 100

    return {
        'p5': p5,
        'p50': p50,
        'p95': p95,
        'prob_beat': prob_beat,
        'prob_severe_dd': prob_severe_dd,
        'sims_cum': sims_cum,
    }
