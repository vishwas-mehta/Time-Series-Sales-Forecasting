# 📈 Time Series Sales Forecasting

A comprehensive time series forecasting project comparing **ARIMA**, **Prophet**, and **LSTM** models on monthly sales data. This project demonstrates different approaches to time series forecasting with detailed analysis and model comparison.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

## 🎯 Project Overview

This project implements three popular time series forecasting methods:

| Model | Type | Strengths |
|-------|------|-----------|
| **ARIMA** | Statistical | Interpretable, good for linear trends |
| **Prophet** | Additive Model | Handles seasonality, holidays, missing data |
| **LSTM** | Deep Learning | Captures complex non-linear patterns |

## 📁 Project Structure

```
Time-Series-Sales-Forecasting/
├── data/
│   └── raw/
│       └── monthly_sales.csv      # 5 years of monthly sales data
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory Data Analysis
│   ├── 02_arima_model.ipynb       # ARIMA Implementation
│   ├── 03_prophet_model.ipynb     # Prophet Implementation
│   ├── 04_lstm_model.ipynb        # LSTM Implementation
│   └── 05_model_comparison.ipynb  # Model Comparison & Results
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py      # Data loading & preprocessing
│   ├── arima_forecaster.py        # ARIMA model class
│   ├── prophet_forecaster.py      # Prophet model class
│   ├── lstm_forecaster.py         # LSTM model class
│   └── utils.py                   # Evaluation metrics & plotting
├── models/                        # Saved model files
├── reports/
│   └── figures/                   # Generated visualizations
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/vishwas-mehta/Time-Series-Sales-Forecasting.git
cd Time-Series-Sales-Forecasting
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📊 Dataset

The project uses a synthetic monthly sales dataset with the following characteristics:

- **Time Period**: 5 years (60 months)
- **Features**: Date, Sales
- **Patterns**: Trend, Seasonality, Random Noise

## 🔬 Models Implemented

### 1. ARIMA (AutoRegressive Integrated Moving Average)
- Automatic parameter selection using AIC
- Stationarity testing with ADF test
- Seasonal decomposition

### 2. Prophet
- Facebook's forecasting library
- Handles multiple seasonalities
- Trend changepoint detection

### 3. LSTM (Long Short-Term Memory)
- Deep learning approach
- Sequence-to-sequence prediction
- Handles complex non-linear patterns

## 📈 Usage

### Using the Source Modules

```python
from src.data_preprocessing import load_data, prepare_data
from src.arima_forecaster import ARIMAForecaster
from src.prophet_forecaster import ProphetForecaster
from src.lstm_forecaster import LSTMForecaster

# Load data
df = load_data('data/raw/monthly_sales.csv')

# ARIMA Forecast
arima = ARIMAForecaster()
arima.fit(train_data)
predictions = arima.predict(steps=12)

# Prophet Forecast
prophet = ProphetForecaster()
prophet.fit(train_data)
predictions = prophet.predict(periods=12)

# LSTM Forecast
lstm = LSTMForecaster(lookback=12)
lstm.fit(train_data)
predictions = lstm.predict(steps=12)
```

### Running Notebooks

Navigate to the `notebooks/` directory and run them in order:
1. `01_eda.ipynb` - Understand the data
2. `02_arima_model.ipynb` - ARIMA implementation
3. `03_prophet_model.ipynb` - Prophet implementation
4. `04_lstm_model.ipynb` - LSTM implementation
5. `05_model_comparison.ipynb` - Compare all models

## 📉 Model Evaluation Metrics

- **MAE** (Mean Absolute Error) - Average absolute difference between predictions and actual values
- **RMSE** (Root Mean Square Error) - Square root of average squared errors
- **MAPE** (Mean Absolute Percentage Error) - Percentage-based error metric
- **R² Score** (Coefficient of Determination) - Proportion of variance explained by the model

## 🛠️ Technologies Used

- **Python** - Core programming language
- **Pandas & NumPy** - Data manipulation
- **Matplotlib & Seaborn** - Visualization
- **Statsmodels** - ARIMA implementation
- **Prophet** - Facebook's forecasting library
- **TensorFlow/Keras** - LSTM implementation
- **Scikit-learn** - Data preprocessing

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

**Vishwas Mehta** - [GitHub](https://github.com/vishwas-mehta)

---

⭐ Star this repository if you found it helpful!
