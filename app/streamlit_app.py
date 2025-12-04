import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------
# PAGE CONFIG & STYLES
# -----------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
)

# Basic custom CSS
st.markdown(
    """
    <style>
    .main > div {
        padding-top: 1rem;
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 0.75rem;
        border: 1px solid #333333;
        background: #111827;
    }
    .success-result {
        border-left: 5px solid #10b981;
    }
    .error-result {
        border-left: 5px solid #ef4444;
    }
    .small-text {
        font-size: 0.85rem;
        color: #9ca3af;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------
# LOAD MODEL ARTIFACTS
# -----------------------
model = joblib.load("churn_model_xgb.pkl")
scaler = joblib.load("scaler.pkl")
num_cols = joblib.load("num_cols.pkl")
feature_cols = joblib.load("feature_cols.pkl")

# -----------------------
# HEADER
# -----------------------
st.title("📉 Customer Churn Prediction Dashboard")
st.markdown(
    """
Use this tool to estimate whether a telecom customer is likely to **churn**  
based on their contract, services, and billing details.
"""
)

st.markdown("---")

# -----------------------
# SIDEBAR INPUTS
# -----------------------
st.sidebar.header("⚙️ Customer Inputs")

st.sidebar.subheader("👤 Demographics")
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
senior = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.sidebar.selectbox("Partner", ["No", "Yes"])
dependents = st.sidebar.selectbox("Dependents", ["No", "Yes"])

st.sidebar.subheader("📆 Account Tenure")
tenure = st.sidebar.number_input("Tenure (months)", min_value=0, max_value=100, value=12)

st.sidebar.subheader("📞 Phone & Internet")
phone_service = st.sidebar.selectbox("Phone Service", ["No", "Yes"])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
online_backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

st.sidebar.subheader("💳 Contract & Billing")
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["No", "Yes"])
payment_method = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
monthly_charges = st.sidebar.number_input("Monthly Charges", min_value=0.0, max_value=500.0, value=70.0)
total_charges = st.sidebar.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=2000.0)

# -----------------------
# BUILD INPUT ROW
# -----------------------
raw_input = {
    "gender": [gender],
    "SeniorCitizen": [1 if senior == "Yes" else 0],
    "Partner": [partner],
    "Dependents": [dependents],
    "tenure": [tenure],
    "PhoneService": [phone_service],
    "MultipleLines": [multiple_lines],
    "InternetService": [internet_service],
    "OnlineSecurity": [online_security],
    "OnlineBackup": [online_backup],
    "DeviceProtection": [device_protection],
    "TechSupport": [tech_support],
    "StreamingTV": [streaming_tv],
    "StreamingMovies": [streaming_movies],
    "Contract": [contract],
    "PaperlessBilling": [paperless_billing],
    "PaymentMethod": [payment_method],
    "MonthlyCharges": [monthly_charges],
    "TotalCharges": [total_charges],
}
input_df = pd.DataFrame(raw_input)

# -----------------------
# MAIN LAYOUT
# -----------------------
left_col, right_col = st.columns([2, 1])

# ---- Customer Summary (nice table) ----
with left_col:
    st.subheader("🔍 Customer Summary")

    pretty_df = input_df.copy()
    pretty_df.columns = (
        pretty_df.columns
        .str.replace("_", " ", regex=False)
        .str.replace("SeniorCitizen", "Senior Citizen", regex=False)
        .str.replace("PhoneService", "Phone Service", regex=False)
        .str.replace("MultipleLines", "Multiple Lines", regex=False)
        .str.replace("InternetService", "Internet Service", regex=False)
        .str.replace("OnlineSecurity", "Online Security", regex=False)
        .str.replace("OnlineBackup", "Online Backup", regex=False)
        .str.replace("DeviceProtection", "Device Protection", regex=False)
        .str.replace("TechSupport", "Tech Support", regex=False)
        .str.replace("StreamingTV", "Streaming TV", regex=False)
        .str.replace("StreamingMovies", "Streaming Movies", regex=False)
        .str.replace("PaperlessBilling", "Paperless Billing", regex=False)
        .str.replace("PaymentMethod", "Payment Method", regex=False)
        .str.replace("MonthlyCharges", "Monthly Charges", regex=False)
        .str.replace("TotalCharges", "Total Charges", regex=False)
    )

    summary_df = pretty_df.T.reset_index()
    summary_df.columns = ["Feature", "Value"]

    st.dataframe(
        summary_df,
        hide_index=True,
        use_container_width=True,
    )

# ---- Prediction Card ----
with right_col:
    st.subheader("🎯 Prediction")
    predict_button = st.button("Run Churn Prediction")

    if predict_button:
        # Preprocess
        input_encoded = pd.get_dummies(input_df, drop_first=True)

        for col in feature_cols:
            if col not in input_encoded.columns:
                input_encoded[col] = 0

        input_encoded = input_encoded[feature_cols]
        input_encoded[num_cols] = scaler.transform(input_encoded[num_cols])

        # Predict
        prob = model.predict_proba(input_encoded)[:, 1][0]
        pred = model.predict(input_encoded)[0]

        if pred == 1:
            css_class = "result-card error-result"
            title_text = "Customer is LIKELY to churn"
            emoji = "⚠️"
        else:
            css_class = "result-card success-result"
            title_text = "Customer is NOT likely to churn"
            emoji = "✅"

        st.markdown(
            f"""
            <div class="{css_class}">
                <h3>{emoji} {title_text}</h3>
                <p>Estimated churn probability: <strong>{prob:.2%}</strong></p>
                <p class="small-text">
                    This prediction is based on a machine learning model trained on historical Telco customer data.
                    It should be used as a decision-support tool, not a guarantee.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# -----------------------
# ABOUT SECTION
# -----------------------
st.markdown("---")
st.subheader("ℹ️ About this model")
st.markdown(
    """
- **Model:** XGBoost classifier trained on the Telco Customer Churn dataset  
- **Key features:** contract type, tenure, monthly & total charges, phone/internet services, and more  
- **Goal:** Help identify **high-risk customers** so retention teams can take proactive actions
"""
)
