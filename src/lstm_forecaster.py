"""
LSTM Forecaster Module
======================

This module provides an LSTM-based forecasting class for time series prediction.
Uses TensorFlow/Keras for deep learning implementation.
"""

import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class LSTMForecaster:
    """
    LSTM Forecaster for time series prediction.
    
    Parameters
    ----------
    lookback : int
        Number of previous time steps to use as input features
    units : int
        Number of LSTM units
    dropout : float
        Dropout rate for regularization
    epochs : int
        Maximum number of training epochs
    batch_size : int
        Training batch size
        
    Attributes
    ----------
    model : Sequential
        Keras LSTM model
    scaler : MinMaxScaler
        Data scaler for normalization
    history : History
        Training history
    """
    
    def __init__(self,
                 lookback: int = 12,
                 units: int = 50,
                 dropout: float = 0.2,
                 epochs: int = 100,
                 batch_size: int = 16):
        
        self.lookback = lookback
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.history = None
        self.train_scaled = None
        
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM input.
        
        Parameters
        ----------
        data : np.ndarray
            Scaled input data
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            X (input sequences) and y (targets)
        """
        X, y = [], []
        for i in range(self.lookback, len(data)):
            X.append(data[i-self.lookback:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)
    
    def _build_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """
        Build the LSTM model architecture.
        
        Parameters
        ----------
        input_shape : tuple
            Shape of input data (lookback, features)
            
        Returns
        -------
        Sequential
            Compiled Keras model
        """
        model = Sequential([
            # First LSTM layer with return sequences for stacking
            LSTM(units=self.units, return_sequences=True, 
                 input_shape=input_shape),
            Dropout(self.dropout),
            
            # Second LSTM layer
            LSTM(units=self.units, return_sequences=True),
            Dropout(self.dropout),
            
            # Third LSTM layer
            LSTM(units=self.units // 2, return_sequences=False),
            Dropout(self.dropout),
            
            # Dense layers
            Dense(units=25, activation='relu'),
            Dense(units=1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def fit(self,
            data: Union[pd.Series, np.ndarray],
            validation_split: float = 0.1,
            verbose: int = 1) -> 'LSTMForecaster':
        """
        Fit the LSTM model to the data.
        
        Parameters
        ----------
        data : pd.Series or np.ndarray
            Training time series data
        validation_split : float
            Fraction of data to use for validation
        verbose : int
            Verbosity mode (0, 1, or 2)
            
        Returns
        -------
        self
            Fitted forecaster object
        """
        # Convert to numpy if needed
        if isinstance(data, pd.DataFrame):
            data = data.values.flatten()
        elif isinstance(data, pd.Series):
            data = data.values
        
        # Scale data
        data_reshaped = data.reshape(-1, 1)
        self.train_scaled = self.scaler.fit_transform(data_reshaped)
        
        # Create sequences
        X, y = self._create_sequences(self.train_scaled)
        
        # Reshape for LSTM [samples, time steps, features]
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        # Build model
        self.model = self._build_model(input_shape=(X.shape[1], 1))
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, 
                         restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, 
                             patience=5, min_lr=0.0001)
        ]
        
        # Train model
        self.history = self.model.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self
    
    def predict(self,
                steps: int = 12,
                last_sequence: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate forecasts for future time steps.
        
        Parameters
        ----------
        steps : int
            Number of steps to forecast
        last_sequence : np.ndarray, optional
            Last sequence to use for prediction (if None, uses training data)
            
        Returns
        -------
        np.ndarray
            Forecasted values (inverse scaled)
        """
        if self.model is None:
            raise ValueError("Model must be fitted before prediction. Call fit() first.")
        
        # Get last sequence from training data
        if last_sequence is None:
            last_sequence = self.train_scaled[-self.lookback:].flatten()
        
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(steps):
            # Reshape for prediction
            X = current_sequence.reshape(1, self.lookback, 1)
            
            # Predict next value
            pred = self.model.predict(X, verbose=0)[0, 0]
            predictions.append(pred)
            
            # Update sequence
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = pred
        
        # Inverse transform predictions
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions)
        
        return predictions.flatten()
    
    def plot_training_history(self, figsize: Tuple[int, int] = (12, 4)):
        """
        Plot training and validation loss.
        
        Parameters
        ----------
        figsize : tuple
            Figure size
        """
        import matplotlib.pyplot as plt
        
        if self.history is None:
            raise ValueError("Model must be fitted first.")
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].set_title('Model Loss', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # MAE
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title('Mean Absolute Error', fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def get_model_summary(self) -> str:
        """
        Get model architecture summary.
        
        Returns
        -------
        str
            Model summary
        """
        if self.model is None:
            raise ValueError("Model must be fitted first.")
        
        # Capture summary
        stringlist = []
        self.model.summary(print_fn=lambda x: stringlist.append(x))
        return '\n'.join(stringlist)
    
    def save_model(self, filepath: str):
        """
        Save the trained model.
        
        Parameters
        ----------
        filepath : str
            Path to save the model
        """
        if self.model is None:
            raise ValueError("Model must be fitted first.")
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a pre-trained model.
        
        Parameters
        ----------
        filepath : str
            Path to the saved model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def summary(self) -> dict:
        """
        Get forecaster configuration summary.
        
        Returns
        -------
        dict
            Configuration parameters
        """
        return {
            'lookback': self.lookback,
            'units': self.units,
            'dropout': self.dropout,
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'trained': self.model is not None
        }
