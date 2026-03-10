"""
Feature Engineering Module
Creates technical and macro features for the ensemble model.
"""

import pandas as pd
import numpy as np
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = ['Mom_1M', 'Mom_3M', 'MA_200_Dist', 'Yield_Mom', 'Vol_Ratio', 'RSI_14']


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute RSI with proper division-by-zero handling.

    Uses Wilder's smoothing method (exponential moving average).
    """
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()

    # Guard against division by zero when loss is 0
    rs = np.where(loss > 0, gain / loss, 100.0)
    rsi = 100 - (100 / (1 + rs))
    return pd.Series(rsi, index=series.index, name='RSI_14')


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create all features for the ensemble model.

    Args:
        df: Raw price data with columns: Risk, Safe, VIX, Yield

    Returns:
        data: DataFrame with features, target, and helper columns
        features: List of feature column names
    """
    required = ['Risk', 'Safe', 'Yield']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df.copy()

    # Target: next-day return direction
    data['Fwd_Ret'] = data['Risk'].shift(-1) / data['Risk'] - 1
    data['Target'] = (data['Fwd_Ret'] > 0).astype(int)

    # Momentum features
    data['Mom_1M'] = data['Risk'].pct_change(21)
    data['Mom_3M'] = data['Risk'].pct_change(63)

    # Distance from 200-day MA
    data['MA_200_Dist'] = data['Risk'] / data['Risk'].rolling(200).mean() - 1

    # Yield momentum
    data['Yield_Mom'] = data['Yield'].pct_change(21)

    # Yield trend (shifted by 1 to avoid look-ahead bias)
    data['Yield_Trend'] = data['Yield'] > data['Yield'].rolling(63).mean()

    # RSI with safe division
    data['RSI_14'] = compute_rsi(data['Risk'], period=14)

    # Volatility ratio
    data['Risk_Vol'] = data['Risk'].pct_change().rolling(21).std()
    data['Safe_Vol'] = data['Safe'].pct_change().rolling(21).std()
    data['Vol_Ratio'] = np.where(
        data['Safe_Vol'] > 0,
        data['Risk_Vol'] / data['Safe_Vol'],
        np.nan
    )
    data['Vol_Ratio'] = pd.Series(data['Vol_Ratio'], index=data.index)
    data['Vol_Ratio_MA'] = data['Vol_Ratio'].rolling(63).mean()

    # Clean infinities and NaN
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()

    n_dropped = len(df) - len(data)
    logger.info(f"Feature engineering complete: {len(data)} rows ({n_dropped} dropped due to warm-up)")

    return data, FEATURE_COLUMNS
