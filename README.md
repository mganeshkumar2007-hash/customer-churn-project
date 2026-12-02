# Telecom Customer Churn Analysis & Prediction

## Project Overview

This project analyzes telecom customer subscription data and uses Machine Learning to predict customer churn (`churn`). It is structured for seamless execution in **Google Colab** as well as local Python environments.

## Dataset

* **File:** `churn_data.csv` (2,000 customer subscription records)
* **Target Variable:** `churn` (`0` = Retained subscriber, `1` = Churned customer)
* **Features:** Billing and account metrics (`tenure_months`, `monthly_charges`, `total_charges`, `support_calls`, `contract_type`).

## Project Structure

```text
customer-churn-project/
├── churn_prediction.py      # Standalone Python pipeline (data generation, EDA, training, & evaluation)
├── churn_analysis.ipynb     # Complete Google Colab notebook (EDA charts, training, & classification report)
├── churn_data.csv           # Cleaned telecom customer churn dataset
├── churn_model.joblib       # Pre-trained Random Forest Classifier model
├── churn_eda.png            # Exploratory Data Analysis visualization chart
├── README.md                # Project documentation & summary
└── requirements.txt         # Python package dependencies
```

## Model Performance

* **Algorithm:** Random Forest Classifier (`n_estimators=150`, `max_depth=8`)
* **Test Accuracy:** **71.75%**

## Quick Start

1. **Google Colab:** Upload `churn_analysis.ipynb` and `churn_data.csv` to Google Colab and run all cells.
2. **Local Environment:**
   ```bash
   pip install -r requirements.txt
   python churn_prediction.py
   ```
