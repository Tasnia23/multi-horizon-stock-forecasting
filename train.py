import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from utils import load_data, create_sequences
import joblib


def train_model(ticker, horizon):
    df, window_size = load_data(ticker, horizon)

    train_size = int(len(df) * 0.8)
    train = df.iloc[:train_size]

    feature_cols = [col for col in df.columns if col != 'Target']

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train = scaler_X.fit_transform(train[feature_cols])
    y_train = scaler_y.fit_transform(train[['Target']])

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, window_size)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(window_size, X_train_seq.shape[2])),
        Dropout(0.2),
        LSTM(32),
        Dense(16, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')

    model.fit(X_train_seq, y_train_seq,
              epochs=50,
              batch_size=32,
              verbose=0)

    model_path = f"models/{ticker}_H{horizon}.keras"
    model.save(model_path)

 

    joblib.dump(scaler_X, f"models/{ticker}_H{horizon}_scalerX.pkl")
    joblib.dump(scaler_y, f"models/{ticker}_H{horizon}_scalery.pkl")


    return model, scaler_X, scaler_y, window_size
