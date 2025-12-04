# 📉 Customer Churn Prediction System

An end-to-end machine learning project that predicts whether a telecom customer is likely to **churn** (leave the service) based on their contract, services, and billing details.

The project includes:

- Data cleaning & exploratory data analysis (EDA)
- Feature engineering and preprocessing
- Multiple ML models (Logistic Regression, Random Forest, XGBoost)
- Model evaluation (ROC-AUC, precision, recall, F1-score)
- A **Streamlit web app** for interactive churn prediction

---

## 🚀 Demo

> Replace the image below with a real screenshot of your app.

## 📸 Dashboard Preview

<p align="center">
  <img src="dashboard.png" width="900">
</p>

---

## 📂 Project Structure

```text
customer-churn-ml/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # original dataset
│
├── notebooks/
│   └── churn_colab.ipynb                      # end-to-end EDA + model training
│
├── app/
│   ├── streamlit_app.py                       # web app
│   ├── churn_model_xgb.pkl                    # trained XGBoost model
│   ├── scaler.pkl                             # StandardScaler for numeric columns
│   ├── num_cols.pkl                           # list of numeric feature names
│   └── feature_cols.pkl                       # full feature column order
│
├── requirements.txt
└── README.md
