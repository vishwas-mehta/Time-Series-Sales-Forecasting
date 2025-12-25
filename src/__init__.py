"""
Time Series Sales Forecasting Package
=====================================

This package provides modules for time series forecasting using:
- ARIMA (Statistical approach)
- Prophet (Facebook's forecasting library)
- LSTM (Deep Learning approach)
"""

from .data_preprocessing import load_data, prepare_data, create_sequences
from .utils import calculate_metrics, plot_forecast

__version__ = '1.0.0'
__author__ = 'Vishwas Mehta'
