"""
ARIMA Forecaster Module
=======================

This module provides an ARIMA/SARIMA forecasting class for time series prediction.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
import itertools

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class ARIMAForecaster:
    """
    ARIMA/SARIMA Forecaster for time series prediction.
    
    Parameters
    ----------
    order : tuple, optional
        The (p, d, q) order of the ARIMA model
    seasonal_order : tuple, optional
        The (P, D, Q, s) seasonal order for SARIMA
    auto_select : bool
        If True, automatically select best parameters
        
    Attributes
    ----------
    model : ARIMA or SARIMAX
        Fitted model object
    order : tuple
        ARIMA order parameters
    seasonal_order : tuple
        Seasonal order parameters (if SARIMA)
    fitted_values : np.ndarray
        In-sample fitted values
    """
    
    def __init__(self, 
                 order: Optional[Tuple[int, int, int]] = None,
                 seasonal_order: Optional[Tuple[int, int, int, int]] = None,
                 auto_select: bool = True):
        self.order = order
        self.seasonal_order = seasonal_order
        self.auto_select = auto_select
        self.model = None
        self.fitted_model = None
        self.fitted_values = None
        self.aic = None
        
    def _find_best_params(self, 
                          data: pd.Series,
                          p_range: range = range(0, 3),
                          d_range: range = range(0, 2),
                          q_range: range = range(0, 3),
                          seasonal: bool = True,
                          m: int = 12) -> None:
        """
        Find best ARIMA parameters using grid search based on AIC.
        
        Parameters
        ----------
        data : pd.Series
            Time series data
        p_range, d_range, q_range : range
            Ranges for p, d, q parameters
        seasonal : bool
            Whether to include seasonal component
        m : int
            Seasonal period (12 for monthly data)
        """
        best_aic = float('inf')
        best_order = None
        best_seasonal = None
        
        # Generate parameter combinations
        pdq = list(itertools.product(p_range, d_range, q_range))
        
        if seasonal:
            seasonal_pdq = [(x[0], x[1], x[2], m) for x in 
                           list(itertools.product(range(0, 2), range(0, 2), range(0, 2)))]
        else:
            seasonal_pdq = [(0, 0, 0, 0)]
        
        print("Finding best parameters...")
        total = len(pdq) * len(seasonal_pdq)
        count = 0
        
        for param in pdq:
            for param_seasonal in seasonal_pdq:
                count += 1
                try:
                    if seasonal and param_seasonal != (0, 0, 0, 0):
                        model = SARIMAX(data,
                                       order=param,
                                       seasonal_order=param_seasonal,
                                       enforce_stationarity=False,
                                       enforce_invertibility=False)
                    else:
                        model = ARIMA(data, order=param)
                    
                    results = model.fit()
                    
                    if results.aic < best_aic:
                        best_aic = results.aic
                        best_order = param
                        best_seasonal = param_seasonal if seasonal else None
                        
                except Exception:
                    continue
                    
        self.order = best_order
        self.seasonal_order = best_seasonal if seasonal else None
        self.aic = best_aic
        print(f"Best ARIMA order: {best_order}")
        if seasonal:
            print(f"Best Seasonal order: {best_seasonal}")
        print(f"Best AIC: {best_aic:.2f}")
    
    def fit(self, 
            data: Union[pd.Series, np.ndarray],
            find_best: bool = None) -> 'ARIMAForecaster':
        """
        Fit the ARIMA model to the data.
        
        Parameters
        ----------
        data : pd.Series or np.ndarray
            Training time series data
        find_best : bool, optional
            Override auto_select for this fit
            
        Returns
        -------
        self
            Fitted forecaster object
        """
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
            
        should_find_best = find_best if find_best is not None else self.auto_select
        
        if should_find_best and self.order is None:
            self._find_best_params(data)
        elif self.order is None:
            # Default order if not specified
            self.order = (1, 1, 1)
            
        # Fit the model
        if self.seasonal_order is not None and self.seasonal_order != (0, 0, 0, 0):
            self.model = SARIMAX(data,
                                order=self.order,
                                seasonal_order=self.seasonal_order,
                                enforce_stationarity=False,
                                enforce_invertibility=False)
        else:
            self.model = ARIMA(data, order=self.order)
            
        self.fitted_model = self.model.fit()
        self.fitted_values = self.fitted_model.fittedvalues
        self.aic = self.fitted_model.aic
        
        return self
    
    def predict(self, 
                steps: int = 12,
                return_conf_int: bool = False,
                alpha: float = 0.05) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Generate forecasts for future time steps.
        
        Parameters
        ----------
        steps : int
            Number of steps to forecast
        return_conf_int : bool
            Whether to return confidence intervals
        alpha : float
            Significance level for confidence intervals
            
        Returns
        -------
        np.ndarray or Tuple
            Forecasted values, optionally with confidence intervals
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before prediction. Call fit() first.")
            
        forecast = self.fitted_model.forecast(steps=steps)
        
        if return_conf_int:
            forecast_obj = self.fitted_model.get_forecast(steps=steps)
            conf_int = forecast_obj.conf_int(alpha=alpha)
            return forecast.values, conf_int.iloc[:, 0].values, conf_int.iloc[:, 1].values
        
        return forecast.values
    
    def get_diagnostics(self):
        """
        Get model diagnostics summary.
        
        Returns
        -------
        dict
            Dictionary containing model diagnostics
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted first.")
            
        return {
            'order': self.order,
            'seasonal_order': self.seasonal_order,
            'aic': self.fitted_model.aic,
            'bic': self.fitted_model.bic,
            'log_likelihood': self.fitted_model.llf
        }
    
    def plot_diagnostics(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Plot model diagnostics.
        
        Parameters
        ----------
        figsize : tuple
            Figure size
        """
        import matplotlib.pyplot as plt
        
        if self.fitted_model is None:
            raise ValueError("Model must be fitted first.")
            
        self.fitted_model.plot_diagnostics(figsize=figsize)
        plt.tight_layout()
        plt.show()
    
    def summary(self) -> str:
        """
        Get model summary.
        
        Returns
        -------
        str
            Model summary
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted first.")
        return self.fitted_model.summary()
