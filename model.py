"""
Ensemble Model Module
Trains RF + GBM ensemble with regime detection overlay.
"""

import pandas as pd
import numpy as np
import logging
from typing import List, Tuple
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

logger = logging.getLogger(__name__)


def train_ensemble(
    data: pd.DataFrame,
    features: List[str],
    embargo_months: int = 4,
    train_pct: float = 0.40,
    rf_params: dict = None,
    gb_params: dict = None,
) -> Tuple[pd.DataFrame, RandomForestClassifier, pd.DataFrame]:
    """
    Train RF + GBM ensemble with walk-forward split and regime detection.

    Args:
        data: Feature-engineered DataFrame
        features: List of feature column names
        embargo_months: Gap between train and test (prevents leakage)
        train_pct: Fraction of data used for training
        rf_params: Override RandomForest hyperparameters
        gb_params: Override GradientBoosting hyperparameters

    Returns:
        test_data: Test DataFrame with signals and regime labels
        rf_model: Fitted RandomForest (for SHAP analysis)
        train_data: Training DataFrame
    """
    if not 0.0 < train_pct < 1.0:
        raise ValueError(f"train_pct must be between 0 and 1, got {train_pct}")

    split = int(len(data) * train_pct)
    embargo_days = int((embargo_months / 12) * 252)
    test_start = split + embargo_days

    if test_start >= len(data):
        logger.warning(f"Embargo too large ({embargo_days} days), reducing to 1 day gap")
        test_start = split + 1

    train = data.iloc[:split]
    test = data.iloc[test_start:].copy()

    if len(train) < 100:
        raise ValueError(f"Training set too small: {len(train)} rows (need >= 100)")
    if len(test) < 50:
        raise ValueError(f"Test set too small: {len(test)} rows (need >= 50)")

    X_tr, y_tr = train[features], train['Target']
    X_te = test[features]

    # Default hyperparameters (intentionally constrained to prevent overfitting)
    _rf_params = dict(n_estimators=100, max_depth=3, min_samples_leaf=15, random_state=42)
    _gb_params = dict(n_estimators=100, max_depth=3, learning_rate=0.01, random_state=42)
    if rf_params:
        _rf_params.update(rf_params)
    if gb_params:
        _gb_params.update(gb_params)

    rf = RandomForestClassifier(**_rf_params)
    gb = GradientBoostingClassifier(**_gb_params)

    rf.fit(X_tr, y_tr)
    gb.fit(X_tr, y_tr)

    logger.info(f"Models trained on {len(train)} rows, testing on {len(test)} rows")

    # Ensemble probability averaging
    prob_rf = rf.predict_proba(X_te)[:, 1]
    prob_gb = gb.predict_proba(X_te)[:, 1]

    test['Prob_Avg'] = (prob_rf + prob_gb) / 2
    test['Prob_Smooth'] = test['Prob_Avg'].ewm(span=10).mean()

    # Signal generation with hysteresis band
    conditions = [test['Prob_Smooth'] > 0.48, test['Prob_Smooth'] < 0.43]
    choices = [1, 0]
    test['Raw_Signal'] = np.select(conditions, choices, default=np.nan)
    test['Signal'] = test['Raw_Signal'].ffill().fillna(1)

    # Regime detection overrides
    test = _apply_regime_detection(test)

    return test, rf, train


def _apply_regime_detection(test: pd.DataFrame) -> pd.DataFrame:
    """Apply regime-based signal overrides."""
    risk_off = (
        (test['MA_200_Dist'] < -0.02)
        & (test['Vol_Ratio'] > test['Vol_Ratio_MA'] * 1.05)
        & (test['RSI_14'] > 35)
    )
    panic = (
        (test['MA_200_Dist'] < -0.10) | (test['Mom_1M'] < -0.15)
    ) & (test['Vol_Ratio'] > test['Vol_Ratio_MA'] * 1.15)

    test.loc[risk_off | panic, 'Signal'] = 0

    test['Regime'] = 'Normal'
    test.loc[risk_off, 'Regime'] = 'Risk-Off'
    test.loc[panic, 'Regime'] = 'Panic'

    regime_counts = test['Regime'].value_counts()
    logger.info(f"Regime distribution: {regime_counts.to_dict()}")

    return test
