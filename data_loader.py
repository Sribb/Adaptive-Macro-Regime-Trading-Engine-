"""
Data Loader Module
Handles downloading and preprocessing financial data with proper error handling
and date alignment.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import logging
from typing import List, Tuple, Optional, Dict
from datetime import datetime

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles financial data ingestion with caching, error handling,
    and date alignment.
    """

    REQUIRED_COLUMNS = ['Risk', 'Safe', 'VIX', 'Yield']

    def __init__(self, start_date: str = "1993-01-01", end_date: str = None):
        self.start_date = start_date
        self.end_date = end_date
        self.data_cache: Dict[str, pd.Series] = {}

    def download_asset(self, ticker: str) -> pd.Series:
        """
        Download a single asset's price history.

        Args:
            ticker: Asset ticker symbol

        Returns:
            pd.Series: Daily closing prices

        Raises:
            ValueError: If download fails or returns empty data
        """
        if ticker in self.data_cache:
            return self.data_cache[ticker]

        try:
            kwargs = dict(start=self.start_date, progress=False)
            if self.end_date:
                kwargs['end'] = self.end_date

            df = yf.download(ticker, **kwargs)

            if df.empty:
                raise ValueError(f"No data returned for {ticker}")

            # Handle MultiIndex columns (yfinance >= 0.2.x)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)

            if 'Close' in df.columns:
                series = df['Close']
            else:
                series = df.iloc[:, 0]

            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]

            series.name = ticker
            self.data_cache[ticker] = series
            logger.info(f"Downloaded {ticker}: {len(series)} rows ({series.index[0]} to {series.index[-1]})")
            return series

        except Exception as e:
            logger.error(f"Failed to download {ticker}: {e}")
            raise ValueError(f"Failed to download {ticker}: {e}")

    def load_trading_data(self, risk_ticker: str, safe_ticker: str) -> pd.DataFrame:
        """
        Download and align all required data for the trading model.

        Args:
            risk_ticker: High-beta asset ticker (e.g. '^NDX')
            safe_ticker: Risk-free asset ticker (e.g. 'VUSTX')

        Returns:
            pd.DataFrame with columns: Risk, Safe, VIX, Yield
        """
        tickers = [risk_ticker, safe_ticker, '^VIX', '^TNX']
        rename_map = {risk_ticker: 'Risk', safe_ticker: 'Safe', '^VIX': 'VIX', '^TNX': 'Yield'}

        kwargs = dict(start=self.start_date, progress=False)
        if self.end_date:
            kwargs['end'] = self.end_date

        df = yf.download(tickers, **kwargs)['Close']
        df.ffill(inplace=True)
        df.dropna(inplace=True)

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        df = df.rename(columns=rename_map)

        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns after download: {missing}")

        if len(df) < 252:
            raise ValueError(f"Insufficient data: {len(df)} rows (need at least 252 for 1 year)")

        logger.info(f"Loaded trading data: {len(df)} rows, {df.index[0]} to {df.index[-1]}")
        return df

    def get_date_range(self, data: pd.DataFrame) -> Tuple[datetime, datetime]:
        """Get start and end dates of dataset."""
        return data.index[0], data.index[-1]

    def split_data(
        self,
        data: pd.DataFrame,
        train_pct: float = 0.7
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train/test maintaining temporal order.

        Args:
            data: Time-series data
            train_pct: Fraction for training (0.0 to 1.0)

        Returns:
            train_data, test_data
        """
        if not 0.0 < train_pct < 1.0:
            raise ValueError(f"train_pct must be between 0 and 1, got {train_pct}")
        split_idx = int(len(data) * train_pct)
        return data.iloc[:split_idx], data.iloc[split_idx:]
