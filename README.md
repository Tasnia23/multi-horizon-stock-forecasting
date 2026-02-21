# Multi-Horizon Deep Learning Framework for Financial Time Series Forecasting

An interactive stock forecasting dashboard using LSTM models for multi-horizon prediction (1-day, 1-week, 1-month, 1-year).

## Features

- Multi-company forecasting (AAPL, MSFT, TSLA, AMZN, GOOGL)
- Multi-horizon prediction
- LSTM-based deep learning models
- Live market price integration
- Interactive Plotly candlestick charts
- Forecast impact visualization
- Professional dashboard UI (Streamlit)



## Dashboard Preview

### 1. Main Dashboard
![Main Dashboard](assets/dashboard_main.jpeg)


### 2. Price Chart View
![Price Chart](assets/price_chart.jpeg)


### 3. Forecast Analysis
![Analysis View](assets/analysis_view.jpeg)


### 4. Sidebar Configuration
![Sidebar](assets/sidebar.jpeg)


### 5. Multi-Horizon Forecast Example
![Forecast Example](assets/forecast_example.jpeg)




## Model Architecture

- LSTM-based sequence modeling
- Rolling window time-series framing
- Feature scaling with MinMaxScaler
- Separate horizon-specific models



## Tech Stack

- Python
- Streamlit
- TensorFlow / Keras
- yfinance
- Plotly
- Scikit-learn

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
