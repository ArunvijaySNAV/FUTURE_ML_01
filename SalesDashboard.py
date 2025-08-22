import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ---- Title ----
st.title("📊 AI-Powered Sales Forecasting Dashboard")

# ---- File Upload ----
uploaded_file = st.file_uploader("Upload your Sales CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df["Date"] = pd.to_datetime(df["Date"])
else:
    st.info("No file uploaded. Using sample data...")
    data = {
        "Date": pd.date_range(start="2022-01-01", periods=24, freq="M"),
        "Sales": [200, 220, 250, 240, 300, 310, 330, 360, 400, 420, 390, 410,
                  430, 450, 470, 500, 520, 540, 560, 580, 600, 620, 650, 670
    ]}
    df = pd.DataFrame(data)

# ---- Prepare Data for ML ----
df = df.sort_values("Date").reset_index(drop=True)
df["Month"] = np.arange(len(df))  # Convert dates into numbers
X = df[["Month"]]
y = df["Sales"]

# Train Linear Regression
model = LinearRegression()
model.fit(X, y)

# ---- User Input Date ----
st.subheader("📅 Predict Sales for a Future Date")
future_date = st.date_input("Choose a future date")

if future_date:
    # Find how many months ahead this date is compared to last known date
    last_date = df["Date"].iloc[-1]
    months_ahead = (future_date.year - last_date.year) * 12 + (future_date.month - last_date.month)

    if months_ahead <= 0:
        st.warning("⚠️ Please select a date AFTER the last available sales date.")
    else:
        future_month_num = df["Month"].iloc[-1] + months_ahead
        predicted_sales = model.predict([[future_month_num]])[0]

        st.success(f"📌 Predicted Sales on **{future_date}**: **{predicted_sales:.2f}** units")

        # ---- Plot ----
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df["Date"], df["Sales"], marker="o", label="Actual Sales")
        ax.scatter(future_date, predicted_sales, color="red", label="Predicted Point")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")
        ax.legend()
        st.pyplot(fig)

# ---- Show Data ----
st.subheader("📑 Uploaded Data")
st.dataframe(df[["Date", "Sales"]])
