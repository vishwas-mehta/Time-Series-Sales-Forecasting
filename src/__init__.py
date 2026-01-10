"""
Time Series Sales Forecasting Package
=====================================

This package provides modules for time series forecasting using:
- ARIMA (Statistical approach)
- Prophet (Facebook's forecasting library)
- LSTM (Deep Learning approach)

Author: Vishwas Mehta
License: MIT
Repository: https://github.com/vishwas-mehta/Time-Series-Sales-Forecasting
"""

from .data_preprocessing import (
    load_data, 
    prepare_data, 
    create_sequences,
    train_test_split_ts,
    scale_data,
    check_stationarity
)
from .utils import (
    calculate_metrics, 
    plot_forecast,
    plot_model_comparison,
    plot_all_forecasts,
    create_metrics_table,
    get_best_model
)
from .arima_forecaster import ARIMAForecaster
from .prophet_forecaster import ProphetForecaster
from .lstm_forecaster import LSTMForecaster

__version__ = '1.1.0'
__author__ = 'Vishwas Mehta'
__email__ = 'vishwas.mehta@example.com'
__license__ = 'MIT'

__all__ = [
    # Data preprocessing
    'load_data',
    'prepare_data',
    'create_sequences',
    'train_test_split_ts',
    'scale_data',
    'check_stationarity',
    # Utilities
    'calculate_metrics',
    'plot_forecast',
    'plot_model_comparison',
    'plot_all_forecasts',
    'create_metrics_table',
    'get_best_model',
    # Forecasters
    'ARIMAForecaster',
    'ProphetForecaster',
    'LSTMForecaster',
]
