import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import mean_absolute_error, mean_squared_error

# पेज सेटअप
st.set_page_config(page_title="Car Sales Forecasting (LSTM + Attention)", layout="wide")
st.title("🚗 Car Sales Forecasting using LSTM + Attention")
st.markdown("अपना CSV डेटासेट अपलोड करें और **LSTM + Attention** मॉडल के साथ मासिक बिक्री का अनुमान लगाएं।")

# साइडबार में फ़ाइल अपलोड और सेटिंग्स
st.sidebar.header("⚙️ Settings & Data")
uploaded_file = st.sidebar.file_uploader("Upload Car Sales CSV", type=["csv"])

epochs = st.sidebar.slider("Training Epochs", min_value=50, max_value=500, value=200, step=50)
lookback = st.sidebar.slider("Lookback Window (Months)", min_value=3, max_value=24, value=12)

@st.cache_resource
def train_and_predict(sales_data, lookback_steps, train_epochs):
    # Train-Test Split (आखिरी 12 महीने टेस्टिंग के लिए)
    train_raw = sales_data[:-12]
    test_raw = sales_data[-12:]

    # Normalization (केवल train min/max का उपयोग करके)
    minimum = train_raw.min()
    maximum = train_raw.max()
    scaled_data = (sales_data - minimum) / (maximum - minimum)

    # Sequences बनाना
    X, y = [], []
    for i in range(len(scaled_data) - lookback_steps):
        X.append(scaled_data[i:i + lookback_steps])
        y.append(scaled_data[i + lookback_steps])

    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    X_train, y_train = X[:-12], y[:-12]
    X_test, y_test = X[-12:], y[-12:]

    # LSTM + Attention मॉडल
    tf.random.set_seed(42)
    inputs = layers.Input(shape=(lookback_steps, 1))
    x = layers.LSTM(50, return_sequences=True)(inputs)
    x = layers.Attention()([x, x])
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(1)(x)

    att_model = models.Model(inputs, outputs)
    att_model.compile(optimizer='adam', loss='mse')
    att_model.fit(X_train, y_train, epochs=train_epochs, verbose=0)

    # Prediction और वापस असली स्केल में बदलना
    att_pred_scaled = att_model.predict(X_test, verbose=0)
    att_pred = att_pred_scaled.flatten() * (maximum - minimum) + minimum

    return test_raw, att_pred

if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    
    # कार मॉडल चुनने का विकल्प
    available_models = ["All Models (Total Sales)"] + sorted(df_raw['model'].unique().tolist())
    selected_model = st.sidebar.selectbox("Select Car Model", available_models)

    if selected_model == "All Models (Total Sales)":
        monthly_df = df_raw.groupby('month')['sales'].sum().reset_index()
    else:
        monthly_df = df_raw[df_raw['model'] == selected_model].groupby('month')['sales'].sum().reset_index()

    monthly_df['month'] = pd.to_datetime(monthly_df['month'])
    monthly_df = monthly_df.sort_values('month').set_index('month')

    dates = monthly_df.index
    sales = monthly_df['sales'].values.astype('float32')

    if len(sales) <= lookback + 12:
        st.error(f"डेटा बहुत कम है! कम से कम {lookback + 13} महीनों का डेटा होना ज़रूरी है।")
    else:
        st.subheader(f"📊 Selected Data: {selected_model}")
        st.write(f"**Total Months:** {len(sales)} | **Train Months:** {len(sales) - 12} | **Test Months:** 12")

        if st.button("🚀 Train Model & Forecast"):
            with st.spinner("LSTM + Attention मॉडल ट्रेन हो रहा है... कृपया प्रतीक्षा करें।"):
                test_raw, att_pred = train_and_predict(sales, lookback, epochs)

            # Metrics की गणना
            mae = mean_absolute_error(test_raw, att_pred)
            rmse = np.sqrt(mean_squared_error(test_raw, att_pred))
            # शून्य से भाग (division by zero) से बचने के लिए सुरक्षित MAPE
            non_zero = test_raw != 0
            mape = np.mean(np.abs((test_raw[non_zero] - att_pred[non_zero]) / test_raw[non_zero])) * 100 if np.any(non_zero) else 0.0

            # Metrics दिखाना
            col1, col2, col3 = st.columns(3)
            col1.metric("MAE (Mean Absolute Error)", f"{mae:.2f}")
            col2.metric("RMSE (Root Mean Squared Error)", f"{rmse:.2f}")
            col3.metric("MAPE (%)", f"{mape:.2f}%")

            # ग्राफ़ प्लॉट करना
            st.subheader("📈 Actual vs Predicted Car Sales (Last 12 Months)")
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(dates[-12:], test_raw, label='Actual Car Sales', color='black', linewidth=2, marker='o')
            ax.plot(dates[-12:], att_pred, label='LSTM + Attention Prediction', color='#1f77b4', linewidth=2, marker='d')
            ax.set_title(f'{selected_model} - Sales Forecasting Comparison')
            ax.set_xlabel('Date')
            ax.set_ylabel('Cars Sold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

            # Actual बनाम Predicted की टेबल
            st.subheader("📋 Forecast Data Table")
            results_df = pd.DataFrame({
                'Month': dates[-12:].strftime('%Y-%m'),
                'Actual Sales': test_raw.astype(int),
                'Predicted Sales': np.round(att_pred, 0).astype(int),
                'Difference': np.round(att_pred - test_raw, 0).astype(int)
            })
            st.dataframe(results_df, use_container_width=True)
else:
    st.info("👈 शुरू करने के लिए बाईं ओर (Sidebar) से अपनी `car_sales_month_model_sales_dwR3mH.csv` फ़ाइल अपलोड करें।")
