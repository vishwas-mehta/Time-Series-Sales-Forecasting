"""
Utility Functions Module
========================

Common utilities for model evaluation, plotting, and metrics calculation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(actual: np.ndarray, 
                      predicted: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive forecast evaluation metrics.
    
    Parameters
    ----------
    actual : np.ndarray
        Actual values
    predicted : np.ndarray
        Predicted values
        
    Returns
    -------
    Dict[str, float]
        Dictionary containing MAE, RMSE, MAPE, and R2
        
    Raises
    ------
    ValueError
        If inputs are empty or have mismatched lengths
    """
    actual = np.array(actual).flatten()
    predicted = np.array(predicted).flatten()
    
    # Input validation
    if len(actual) == 0 or len(predicted) == 0:
        raise ValueError("Input arrays cannot be empty")
    
    if len(actual) != len(predicted):
        raise ValueError(f"Array lengths must match: actual={len(actual)}, predicted={len(predicted)}")
    
    # Check for zero values in actual for MAPE calculation
    if np.any(actual == 0):
        # Use a small epsilon to avoid division by zero
        actual_safe = np.where(actual == 0, 1e-10, actual)
        mape = np.mean(np.abs((actual - predicted) / actual_safe)) * 100
    else:
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'R2': r2
    }


def plot_forecast(train: pd.Series,
                  test: pd.Series,
                  forecast: np.ndarray,
                  title: str = 'Sales Forecast',
                  figsize: Tuple[int, int] = (14, 6),
                  save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot training data, actual test data, and forecasts.
    
    Parameters
    ----------
    train : pd.Series
        Training data with datetime index
    test : pd.Series
        Test data with datetime index
    forecast : np.ndarray
        Forecasted values
    title : str
        Plot title
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the figure
        
    Returns
    -------
    plt.Figure
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Training data
    ax.plot(train.index, train.values, label='Training', 
            color='#2E86AB', linewidth=2)
    
    # Actual test data
    ax.plot(test.index, test.values, label='Actual', 
            color='#1B998B', linewidth=2, marker='o')
    
    # Forecast
    ax.plot(test.index, forecast, label='Forecast', 
            color='#E84855', linewidth=2, linestyle='--', marker='s')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Sales', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_model_comparison(metrics_dict: Dict[str, Dict[str, float]],
                          figsize: Tuple[int, int] = (14, 5),
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    Create bar chart comparing model performance metrics.
    
    Parameters
    ----------
    metrics_dict : dict
        Dictionary of model name -> metrics dict
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    plt.Figure
        Matplotlib figure object
    """
    models = list(metrics_dict.keys())
    metrics = ['MAE', 'RMSE', 'MAPE']
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))
    
    for idx, metric in enumerate(metrics):
        values = [metrics_dict[model][metric] for model in models]
        bars = axes[idx].bar(models, values, color=colors)
        axes[idx].set_title(metric, fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Value')
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, val in zip(bars, values):
            axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                          f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_all_forecasts(train: pd.Series,
                       test: pd.Series,
                       forecasts_dict: Dict[str, np.ndarray],
                       figsize: Tuple[int, int] = (14, 6),
                       save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot all model forecasts on a single chart.
    
    Parameters
    ----------
    train : pd.Series
        Training data
    test : pd.Series
        Test data
    forecasts_dict : dict
        Model name -> forecast array
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    plt.Figure
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = {
        'ARIMA': '#E84855',
        'Prophet': '#9B59B6',
        'LSTM': '#F39C12'
    }
    
    # Training data
    ax.plot(train.index, train.values, label='Training', 
            color='#2E86AB', linewidth=2, alpha=0.7)
    
    # Actual test data
    ax.plot(test.index, test.values, label='Actual', 
            color='#1B998B', linewidth=2.5, marker='o', markersize=8)
    
    # Forecasts
    for model_name, forecast in forecasts_dict.items():
        color = colors.get(model_name, '#333333')
        ax.plot(test.index, forecast, label=f'{model_name} Forecast',
                color=color, linewidth=2, linestyle='--', marker='s', markersize=5)
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Sales', fontsize=12)
    ax.set_title('Model Comparison: All Forecasts', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_metrics_table(metrics_dict: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Create a DataFrame comparing model metrics.
    
    Parameters
    ----------
    metrics_dict : dict
        Dictionary of model name -> metrics dict
        
    Returns
    -------
    pd.DataFrame
        Comparison table
    """
    df = pd.DataFrame(metrics_dict).T
    df.index.name = 'Model'
    
    # Format columns
    df['MAE'] = df['MAE'].map('${:,.2f}'.format)
    df['RMSE'] = df['RMSE'].map('${:,.2f}'.format)
    df['MAPE'] = df['MAPE'].map('{:.2f}%'.format)
    df['R2'] = df['R2'].map('{:.4f}'.format)
    
    return df


def get_best_model(metrics_dict: Dict[str, Dict[str, float]], 
                   metric: str = 'RMSE') -> str:
    """
    Get the best performing model based on a metric.
    
    Parameters
    ----------
    metrics_dict : dict
        Dictionary of model metrics
    metric : str
        Metric to use for comparison (default: RMSE)
        
    Returns
    -------
    str
        Name of best performing model
    """
    best_model = None
    best_value = float('inf')
    
    for model, metrics in metrics_dict.items():
        if metrics[metric] < best_value:
            best_value = metrics[metric]
            best_model = model
    
    return best_model
