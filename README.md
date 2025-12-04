# 📉 Customer Churn Prediction System
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)]()
[![Machine Learning](https://img.shields.io/badge/ML-Classification-green)]()
[![Status](https://img.shields.io/badge/Project-Completed-success)]()

A complete **End-to-End Machine Learning** project that predicts whether a telecom customer is likely to **churn** (leave the service).  
The project includes **exploratory data analysis, model training, feature engineering, XGBoost modeling, and an interactive Streamlit web app**.

---

## 📸 Dashboard Preview

<p align="center">
  <img src="dashboard.png" width="850">
</p>

---

# 📘 Project Overview

Customer churn is a major challenge for subscription-based businesses.  
Identifying customers most likely to churn helps companies take **proactive retention actions** such as discounts, follow-ups, or service improvements.

This project analyzes the **Telco Customer Churn** dataset and delivers:

### ✔ A trained ML model (XGBoost)  
### ✔ A user-friendly dashboard for real-time churn predictions  
### ✔ Insightful visualizations to understand churn behavior  
### ✔ Business recommendations based on model outputs  

---

# 🧠 Key Features

### 🔍 **Exploratory Data Analysis (EDA)**
- Churn distribution  
- Impact of **tenure**, **contract type**, **monthly charges**, **internet service**, etc.  
- Visualizations using seaborn & matplotlib  

### ⚙️ **Data Preprocessing**
- Missing value handling  
- One-hot encoding for categorical features  
- StandardScaler for numeric features  
- Train–test split with stratification  

### 🤖 **Machine Learning Models**
Trained and evaluated:
- Logistic Regression  
- Random Forest  
- **XGBoost (Final Model)**  

Metrics used:
- Accuracy  
- Precision, Recall, F1-Score  
- ROC-AUC  
- Confusion Matrix  

### 🌐 **Interactive Streamlit App**
- Sidebar for user input  
- Customer summary table  
- Real-time churn prediction  
- Probability score with visual highlight  
- Elegant UI / dark theme  

---

# 📊 Dataset Information

**Dataset:** Telco Customer Churn (Kaggle)  
**Rows:** ~7043 customers  
**Columns:** 21 features + target (`Churn`)  

### 🔑 Important Features
- **Demographics:** gender, senior citizen, dependents  
- **Services:** phone, internet, streaming services  
- **Billing:** contract type, paperless billing, payment method  
- **Charges:** monthly charges, total charges  
- **Tenure:** how long a customer has been with the company  

---

# 🧩 Project Structure

```text
customer-churn-ml/
│
├── app/
│   ├── streamlit_app.py
│   ├── churn_model_xgb.pkl
│   ├── scaler.pkl
│   ├── num_cols.pkl
│   └── feature_cols.pkl
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── churn_colab.ipynb
│
├── images/
│   └── dashboard.png
│
├── requirements.txt
└── README.md
