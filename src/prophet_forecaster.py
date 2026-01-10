"""
Prophet Forecaster Module
=========================

This module provides a Prophet-based forecasting class for time series prediction.
Prophet is Facebook's open-source forecasting library.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional, Union, List
import warnings
warnings.filterwarnings('ignore')

try:
    from prophet import Prophet
except ImportError:
    from fbprophet import Prophet

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class ProphetForecaster:
    """
    Prophet Forecaster for time series prediction.
    
    Parameters
    ----------
    yearly_seasonality : bool
        Whether to fit yearly seasonality
    weekly_seasonality : bool
        Whether to fit weekly seasonality
    daily_seasonality : bool
        Whether to fit daily seasonality
    seasonality_mode : str
        'additive' or 'multiplicative'
    changepoint_prior_scale : float
        Flexibility of trend changepoints (default 0.05)
        
    Attributes
    ----------
    model : Prophet
        Prophet model object
    forecast : pd.DataFrame
        Forecast results
    """
    
    def __init__(self,
                 yearly_seasonality: bool = True,
                 weekly_seasonality: bool = False,
                 daily_seasonality: bool = False,
                 seasonality_mode: str = 'additive',
                 changepoint_prior_scale: float = 0.05,
                 holidays: Optional[pd.DataFrame] = None):
        
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.seasonality_mode = seasonality_mode
        self.changepoint_prior_scale = changepoint_prior_scale
        self.holidays = holidays
        
        self.model = None
        self.forecast = None
        self.train_data = None
        
    def _prepare_data(self, 
                      data: Union[pd.DataFrame, pd.Series],
                      date_col: str = 'date',
                      target_col: str = 'sales') -> pd.DataFrame:
        """
        Prepare data in Prophet's required format (ds, y columns).
        
        Parameters
        ----------
        data : pd.DataFrame or pd.Series
            Input data
        date_col : str
            Name of date column
        target_col : str
            Name of target column
            
        Returns
        -------
        pd.DataFrame
            DataFrame with 'ds' and 'y' columns
        """
        if isinstance(data, pd.Series):
            df = data.reset_index()
            df.columns = ['ds', 'y']
        else:
            if date_col in data.columns:
                df = data[[date_col, target_col]].copy()
            else:
                df = data.reset_index()[[date_col, target_col]].copy()
            df.columns = ['ds', 'y']
            
        df['ds'] = pd.to_datetime(df['ds'])
        return df
    
    def fit(self, 
            data: Union[pd.DataFrame, pd.Series],
            date_col: str = 'date',
            target_col: str = 'sales') -> 'ProphetForecaster':
        """
        Fit Prophet model to the data.
        
        Parameters
        ----------
        data : pd.DataFrame or pd.Series
            Training data
        date_col : str
            Name of date column
        target_col : str
            Name of target column
            
        Returns
        -------
        self
            Fitted forecaster object
        """
        # Prepare data
        self.train_data = self._prepare_data(data, date_col, target_col)
        
        # Initialize Prophet model
        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            seasonality_mode=self.seasonality_mode,
            changepoint_prior_scale=self.changepoint_prior_scale,
            holidays=self.holidays
        )
        
        # Add monthly seasonality for monthly data
        self.model.add_seasonality(
            name='monthly',
            period=30.5,
            fourier_order=5
        )
        
        # Fit the model
        self.model.fit(self.train_data)
        
        return self
    
    def predict(self,
                periods: int = 12,
                freq: str = 'MS',
                include_history: bool = False) -> pd.DataFrame:
        """
        Generate forecasts for future periods.
        
        Parameters
        ----------
        periods : int
            Number of future periods to forecast
        freq : str
            Frequency of forecast ('MS' for month start, 'D' for daily)
        include_history : bool
            Whether to include historical predictions
            
        Returns
        -------
        pd.DataFrame
            Forecast results with columns: ds, yhat, yhat_lower, yhat_upper
        """
        if self.model is None:
            raise ValueError("Model must be fitted before prediction. Call fit() first.")
            
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        
        # Generate forecast
        self.forecast = self.model.predict(future)
        
        if include_history:
            return self.forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
        else:
            return self.forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(periods)
    
    def get_forecast_values(self, periods: int = 12) -> np.ndarray:
        """
        Get just the forecasted values as numpy array.
        
        Parameters
        ----------
        periods : int
            Number of periods to return
            
        Returns
        -------
        np.ndarray
            Forecasted values
        """
        if self.forecast is None:
            self.predict(periods=periods)
            
        return self.forecast['yhat'].tail(periods).values
    
    def plot_forecast(self, figsize: Tuple[int, int] = (14, 6)):
        """
        Plot the forecast.
        
        Parameters
        ----------
        figsize : tuple
            Figure size
        """
        import matplotlib.pyplot as plt
        
        if self.model is None or self.forecast is None:
            raise ValueError("Model must be fitted and predictions made first.")
            
        fig = self.model.plot(self.forecast, figsize=figsize)
        plt.title('Prophet Forecast', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Sales', fontsize=12)
        plt.tight_layout()
        return fig
    
    def plot_components(self, figsize: Tuple[int, int] = (14, 10)):
        """
        Plot forecast components (trend, seasonality).
        
        Parameters
        ----------
        figsize : tuple
            Figure size
        """
        import matplotlib.pyplot as plt
        
        if self.model is None or self.forecast is None:
            raise ValueError("Model must be fitted and predictions made first.")
            
        fig = self.model.plot_components(self.forecast, figsize=figsize)
        return fig
    
    def get_changepoints(self) -> pd.DataFrame:
        """
        Get the detected changepoints in the trend.
        
        Returns
        -------
        pd.DataFrame
            Changepoint dates and magnitudes
        """
        if self.model is None:
            raise ValueError("Model must be fitted first.")
            
        return pd.DataFrame({
            'changepoint': self.model.changepoints,
            'delta': self.model.params['delta'].mean(axis=0)
        })
    
    def cross_validate(self,
                       initial: str = '730 days',
                       period: str = '180 days',
                       horizon: str = '365 days') -> pd.DataFrame:
        """
        Perform cross-validation on the model.
        
        Parameters
        ----------
        initial : str
            Initial training period
        period : str
            Period between cutoff dates
        horizon : str
            Forecast horizon
            
        Returns
        -------
        pd.DataFrame
            Cross-validation results
        """
        from prophet.diagnostics import cross_validation, performance_metrics
        
        if self.model is None:
            raise ValueError("Model must be fitted first.")
            
        df_cv = cross_validation(self.model, initial=initial, 
                                  period=period, horizon=horizon)
        df_p = performance_metrics(df_cv)
        
        return df_p
    
    def summary(self) -> dict:
        """
        Get model summary.
        
        Returns
        -------
        dict
            Model configuration and parameters
        """
        return {
            'yearly_seasonality': self.yearly_seasonality,
            'weekly_seasonality': self.weekly_seasonality,
            'daily_seasonality': self.daily_seasonality,
            'seasonality_mode': self.seasonality_mode,
            'changepoint_prior_scale': self.changepoint_prior_scale,
            'n_changepoints': len(self.model.changepoints) if self.model else 0
        }
