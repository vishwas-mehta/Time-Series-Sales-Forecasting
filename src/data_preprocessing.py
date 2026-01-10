"""
Data Preprocessing Module
=========================

This module provides functions for loading, cleaning, and preparing
time series data for forecasting models.
"""

import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load sales data from CSV file.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file
        
    Returns
    -------
    pd.DataFrame
        Loaded dataframe with parsed dates
    """
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    return df


def prepare_data(df: pd.DataFrame, 
                 date_col: str = 'date',
                 target_col: str = 'sales') -> pd.DataFrame:
    """
    Prepare data for time series analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe
    date_col : str
        Name of date column
    target_col : str
        Name of target column
        
    Returns
    -------
    pd.DataFrame
        Prepared dataframe with time features
    """
    df = df.copy()
    
    # Set date as index
    df.set_index(date_col, inplace=True)
    
    # Add time-based features
    df['year'] = df.index.year
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    
    # Add lag features
    for lag in [1, 2, 3, 6, 12]:
        df[f'lag_{lag}'] = df[target_col].shift(lag)
    
    # Add rolling statistics
    df['rolling_mean_3'] = df[target_col].rolling(window=3).mean()
    df['rolling_mean_6'] = df[target_col].rolling(window=6).mean()
    df['rolling_std_3'] = df[target_col].rolling(window=3).std()
    
    return df


def train_test_split_ts(df: pd.DataFrame, 
                        test_size: int = 12,
                        target_col: str = 'sales') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time series data into train and test sets.
    
    Parameters
    ----------
    df : pd.DataFrame
        Full dataframe
    test_size : int
        Number of periods to use for testing
    target_col : str
        Name of target column
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Train and test dataframes
    """
    train = df.iloc[:-test_size]
    test = df.iloc[-test_size:]
    return train, test


def create_sequences(data: np.ndarray, 
                     lookback: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sequences for LSTM model.
    
    Parameters
    ----------
    data : np.ndarray
        Input data array
    lookback : int
        Number of previous time steps to use as input
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        X (input sequences) and y (targets)
    """
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])
        y.append(data[i])
    return np.array(X), np.array(y)


def scale_data(train: np.ndarray, 
               test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Scale data using MinMaxScaler.
    
    Parameters
    ----------
    train : np.ndarray
        Training data
    test : np.ndarray
        Testing data
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray, MinMaxScaler]
        Scaled train, scaled test, and fitted scaler
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train.reshape(-1, 1))
    test_scaled = scaler.transform(test.reshape(-1, 1))
    return train_scaled, test_scaled, scaler


def prepare_prophet_data(df: pd.DataFrame,
                         date_col: str = 'date',
                         target_col: str = 'sales') -> pd.DataFrame:
    """
    Prepare data in Prophet's required format.
    
    Prophet requires columns named 'ds' and 'y'.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    date_col : str
        Name of date column
    target_col : str
        Name of target column
        
    Returns
    -------
    pd.DataFrame
        Dataframe formatted for Prophet
    """
    prophet_df = df.reset_index() if date_col not in df.columns else df.copy()
    prophet_df = prophet_df[[date_col, target_col]].copy()
    prophet_df.columns = ['ds', 'y']
    return prophet_df


def check_stationarity(series: pd.Series) -> dict:
    """
    Perform Augmented Dickey-Fuller test for stationarity.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
        
    Returns
    -------
    dict
        Dictionary containing test results
    """
    from statsmodels.tsa.stattools import adfuller
    
    result = adfuller(series.dropna())
    
    return {
        'test_statistic': result[0],
        'p_value': result[1],
        'critical_values': result[4],
        'is_stationary': result[1] < 0.05
    }


def difference_series(series: pd.Series, 
                      periods: int = 1) -> pd.Series:
    """
    Difference the series to achieve stationarity.
    
    Parameters
    ----------
    series : pd.Series
        Input time series
    periods : int
        Number of periods to difference
        
    Returns
    -------
    pd.Series
        Differenced series
    """
    return series.diff(periods).dropna()
