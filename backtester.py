"""
Backtesting Engine
Simulates trading strategy with transaction costs and slippage.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


def backtest(data: pd.DataFrame, cost_bps: float, slip_bps: float) -> pd.DataFrame:
    """
    Run backtest with friction modeling.

    Args:
        data: DataFrame with Signal, Risk, Safe, Yield, Yield_Trend columns
        cost_bps: Transaction cost in basis points
        slip_bps: Slippage in basis points

    Returns:
        DataFrame with equity curves, drawdowns, and position data
    """
    df = data.copy()

    df['R_ret'] = df['Risk'].pct_change()
    df['S_ret'] = df['Safe'].pct_change()
    df['Cash_ret'] = (df['Yield'] / 100) / 252

    # Shift signal by 1 day (trade on next day's open, not today's close)
    df['Pos'] = df['Signal'].shift(1).fillna(1)

    # Shift yield trend to avoid look-ahead bias
    df['Yield_Trend_Shift'] = df['Yield_Trend'].shift(1).fillna(False)

    # Strategy returns: risk-on → risky asset, risk-off → cash or safe depending on yield trend
    df['Gross'] = np.where(
        df['Pos'] == 1,
        df['R_ret'],
        np.where(df['Yield_Trend_Shift'], df['Cash_ret'], df['S_ret'])
    )

    # Transaction costs on position changes
    df['Turn'] = df['Pos'].diff().abs()
    df['Cost'] = df['Turn'] * (cost_bps + slip_bps) / 10000
    df['Net'] = df['Gross'] - df['Cost']

    # Equity curves
    df['Eq_Strat'] = (1 + df['Net'].fillna(0)).cumprod()
    df['Eq_Risk'] = (1 + df['R_ret'].fillna(0)).cumprod()

    # Drawdowns
    df['DD_Strat'] = df['Eq_Strat'] / df['Eq_Strat'].cummax() - 1
    df['DD_Risk'] = df['Eq_Risk'] / df['Eq_Risk'].cummax() - 1

    turnover = df['Turn'].sum()
    logger.info(f"Backtest complete: {len(df)} days, {turnover:.0f} round-trips, cost={cost_bps}bps + slip={slip_bps}bps")

    return df


def compute_stats(rets: pd.Series) -> Tuple[float, float, float, float, float]:
    """
    Compute strategy performance statistics.

    Returns:
        sharpe: Annualized Sharpe ratio
        sortino: Annualized Sortino ratio
        total_return: Cumulative total return
        ann_return: Annualized return
        max_drawdown: Maximum drawdown (negative value)
    """
    r = rets.dropna()
    if len(r) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    mean_daily = r.mean()
    std_daily = r.std()

    # Sharpe: annualized
    sharpe = (mean_daily / std_daily) * np.sqrt(252) if std_daily > 0 else 0.0

    # Sortino: annualized return / annualized downside deviation
    downside = r[r < 0]
    if len(downside) > 0:
        downside_std = np.sqrt((downside ** 2).mean())  # Semi-deviation (target=0)
        sortino = (mean_daily * 252) / (downside_std * np.sqrt(252)) if downside_std > 0 else 0.0
    else:
        sortino = 0.0

    total_return = (1 + r).prod() - 1
    ann_return = (1 + mean_daily) ** 252 - 1

    # Max drawdown
    cum = (1 + r).cumprod()
    max_drawdown = (cum / cum.cummax() - 1).min()

    return sharpe, sortino, total_return, ann_return, max_drawdown


def compute_drawdown_durations(equity_series: pd.Series) -> dict:
    """
    Compute drawdown duration statistics.

    Returns:
        dict with max_duration, avg_duration, num_drawdowns (in days)
    """
    underwater = equity_series < equity_series.cummax()
    underwater_int = underwater.astype(int)
    changes = underwater_int.diff()

    starts = changes[changes == 1].index.tolist()
    ends = changes[changes == -1].index.tolist()

    if not starts or not ends:
        return {'max_duration': 0, 'avg_duration': 0, 'num_drawdowns': 0}

    if len(ends) < len(starts):
        ends.append(equity_series.index[-1])

    durations = [(end - start).days for start, end in zip(starts[:len(ends)], ends)]

    if not durations:
        return {'max_duration': 0, 'avg_duration': 0, 'num_drawdowns': 0}

    return {
        'max_duration': max(durations),
        'avg_duration': np.mean(durations),
        'num_drawdowns': len(durations),
    }
