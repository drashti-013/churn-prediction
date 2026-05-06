# Customer Churn Prediction System

## Overview
An end-to-end ML pipeline to predict telecom 
customer churn using XGBoost + SHAP.

## Business Problem
Telecom companies lose revenue when customers 
leave. This system predicts churn early so 
companies can take action.

## Live Demo
https://telco-customer-churn-ai.streamlit.app/

## Tech Stack
- Python 3.13
- XGBoost, Scikit-learn
- SMOTE (imbalanced-learn)
- SHAP (Explainability)
- Streamlit (Frontend)

## Project Structure
churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── model/
│   ├── churn_model.pkl
│   ├── encoders.pkl
│   ├── feature_names.pkl
│   └── result.pkl
├── train_model.py
├── app.py
├── requirements.txt
└── README.md

## Key Results
| Model | Recall | AUC |
|---|---|---|
| Logistic Regression | 0.72 | 0.83 |
| Random Forest | 0.59 | 0.81 |
| XGBoost | 0.68 | 0.84 |

## Why Recall?
Missed churn customer = Revenue loss.
Recall prioritized over Accuracy.

## How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train_model.py

# Run app
streamlit run app.py
```

## Features
- 3 ML Models compared
- SMOTE for class imbalance
- SHAP explainability
- Risk segmentation (Low/Medium/High)
- Business recommendation engine
- 5-Fold Cross Validation