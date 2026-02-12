import streamlit as st
import os
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go
import plotly.express as px
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from utils import load_data
from train import train_model

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Stock Forecast Dashboard",
    page_icon="📈",
    layout="wide"
)

# -------------------------------------------------
# UI Styling
# -------------------------------------------------
st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(to right, #E3F2FD, #FCE4EC);
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #8E9EFF, #BFA2DB);
    color: white;
    border-radius: 0 20px 20px 0;
}


/* Sidebar text */
section[data-testid="stSidebar"] .css-1v0mbdj {
    color: white;
}

/* Sidebar labels */
section[data-testid="stSidebar"] label {
    color: white !important;
    font-weight: 600;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #ffffff, #f3f9ff);
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    text-align: center;
}

h1 {
    color: #1F4E79;
}

</style>
""", unsafe_allow_html=True)


# -------------------------------------------------
# Sidebar Controls
# -------------------------------------------------
st.sidebar.header("⚙️ Configuration")

ticker = st.sidebar.selectbox(
    "Select Company",
    ["AAPL", "MSFT", "TSLA", "AMZN", "GOOGL"]
)

horizon_dict = {
    "Tomorrow": 1,
    "1 Week Ahead": 5,
    "1 Month Ahead": 20,
    "1 Year Ahead": 12
}

selected_label = st.sidebar.selectbox(
    "Forecast Period",
    list(horizon_dict.keys())
)

horizon = horizon_dict[selected_label]
horizon_label = selected_label

# -------------------------------------------------
# Load or Train Model
# -------------------------------------------------
model_path = f"models/{ticker}_H{horizon}.keras"

if os.path.exists(model_path):
    model = tf.keras.models.load_model(model_path)
    scaler_y = joblib.load(f"models/{ticker}_H{horizon}_scalery.pkl")
    df, window_size = load_data(ticker, horizon)
else:
    with st.spinner("Training model... Please wait ⏳"):
        model, scaler_X, scaler_y, window_size = train_model(ticker, horizon)
        df, _ = load_data(ticker, horizon)

# -------------------------------------------------
# Always Get Latest REAL Daily Price
# -------------------------------------------------
import yfinance as yf

ticker_data = yf.Ticker(ticker)

try:
    current_price = ticker_data.info.get("regularMarketPrice", None)

    if current_price is None:
        hist = ticker_data.history(period="1d")
        current_price = float(hist["Close"].iloc[-1])
except:
    hist = ticker_data.history(period="1d")
    current_price = float(hist["Close"].iloc[-1])



# -------------------------------------------------
# Prepare Data for Prediction
# -------------------------------------------------
feature_cols = [col for col in df.columns if col != 'Target']

scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[feature_cols])

last_window = scaled[-window_size:]
last_window = np.expand_dims(last_window, axis=0)

prediction = model.predict(last_window)
predicted_price = float(scaler_y.inverse_transform(prediction)[0][0])

price_change = predicted_price - current_price

# -------------------------------------------------
# Header
# -------------------------------------------------
st.title("📈 Multi-Horizon Stock Forecasting Dashboard")
st.markdown("---")

# -------------------------------------------------
# KPI Cards
# -------------------------------------------------
col1, col2, col3 = st.columns(3)

col1.markdown(
    f"""
    <div class="metric-card">
        <h4>📌 Current Price</h4>
        <h2 style="color:#1F77B4;">${current_price:.2f}</h2>
    </div>
    """,
    unsafe_allow_html=True
)

col2.markdown(
    f"""
    <div class="metric-card">
        <h4>🔮 Forecast ({horizon_label})</h4>
        <h2 style="color:#FF7F0E;">${predicted_price:.2f}</h2>
    </div>
    """,
    unsafe_allow_html=True
)

change_color = "#2CA02C" if price_change >= 0 else "#D62728"
arrow = "↑" if price_change >= 0 else "↓"

col3.markdown(
    f"""
    <div class="metric-card">
        <h4>📊 Expected Change</h4>
        <h2 style="color:{change_color};">
            {arrow} ${abs(price_change):.2f}
        </h2>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# -------------------------------------------------
# Tabs Section
# -------------------------------------------------
tab1, tab2 = st.tabs(["📉 Price Chart", "📊 Analysis"])

# ------------------ Price Chart ------------------
with tab1:
    st.subheader("📉 Recent Market Price")

    price_data = yf.download(
        ticker,
        period="6mo",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if price_data is None or price_data.empty:
        st.warning("Market data not available at the moment.")
    else:
        fig = go.Figure()

        fig.add_trace(go.Candlestick(
            x=price_data.index,
            open=price_data['Open'],
            high=price_data['High'],
            low=price_data['Low'],
            close=price_data['Close'],
            name="Price"
        ))

        # Add 20-day moving average (makes it look professional)
        price_data["MA20"] = price_data["Close"].rolling(20).mean()

        fig.add_trace(go.Scatter(
            x=price_data.index,
            y=price_data["MA20"],
            mode="lines",
            name="MA20",
            line=dict(color="orange", width=2)
        ))

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#F4F6FA",
            plot_bgcolor="white",
            height=600,
            xaxis_rangeslider_visible=False
        )

        st.plotly_chart(fig, use_container_width=True)


# ------------------ Analysis Pie Chart ------------------
with tab2:
    st.subheader("📊 Forecast Analysis")

    if price_change >= 0:
        sentiment = ["Expected Gain", "Risk"]
        values = [abs(price_change), current_price]
        colors = ["#2ECC71", "#E74C3C"]
    else:
        sentiment = ["Expected Loss", "Recovery Potential"]
        values = [abs(price_change), current_price]
        colors = ["#E74C3C", "#2ECC71"]

    fig_pie = px.pie(
        names=sentiment,
        values=values,
        color=sentiment,
        color_discrete_sequence=colors,
        hole=0.4
    )

    fig_pie.update_layout(
        template="plotly_white",
        height=500
    )

    st.plotly_chart(fig_pie, use_container_width=True)

st.success("System Running Successfully 🚀")
