import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def load_data(ticker, horizon):
    df = yf.download(ticker, period="5y")

    if horizon <= 20:
        df = df[['Close', 'Volume']]
        df['MA10'] = df['Close'].rolling(10).mean()
        df['MA30'] = df['Close'].rolling(30).mean()
        df['Return'] = df['Close'].pct_change()
        window_size = 30
    else:
        df = df['Close'].resample('M').mean().to_frame()
        window_size = 6

    df.dropna(inplace=True)
    df['Target'] = df['Close'].shift(-horizon if horizon <= 20 else -12)
    df.dropna(inplace=True)

    return df, window_size


def create_sequences(X, y, window):
    Xs, ys = [], []
    for i in range(window, len(X)):
        Xs.append(X[i-window:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)
