import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="IoT Data Analysis", layout="centered")

st.title("📊 IoT Environmental Data Dashboard")
st.write("Upload your IoT sensor CSV data to visualize and analyze environmental patterns.")

# File uploader
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📄 Data Preview")
    st.dataframe(df.head())

    st.subheader("🌡️ Temperature & Humidity Over Time")
    fig, ax = plt.subplots()
    ax.plot(df['timestamp'], df['temperature'],
            label="Temperature (°C)", marker='o')
    ax.plot(df['timestamp'], df['humidity'], label="Humidity (%)", marker='s')
    ax.set_xticklabels(df['timestamp'], rotation=45, ha='right')
    ax.legend()
    st.pyplot(fig)

    st.subheader("📈 Simple Linear Regression")
    X = df[['temperature']]
    y = df['humidity']
    model = LinearRegression()
    model.fit(X, y)
    predicted = model.predict(X)

    fig2, ax2 = plt.subplots()
    ax2.scatter(df['temperature'], df['humidity'],
                color='blue', label="Actual")
    ax2.plot(df['temperature'], predicted, color='red', label="Predicted")
    ax2.set_xlabel("Temperature (°C)")
    ax2.set_ylabel("Humidity (%)")
    ax2.legend()
    st.pyplot(fig2)

    st.info(
        f"Model Coefficient: {model.coef_[0]:.2f}, Intercept: {model.intercept_:.2f}")
else:
    st.warning("Upload a CSV file to continue.")
