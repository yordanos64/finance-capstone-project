# Financial Fraud & Risk Intelligence Platform

[![CI Pipeline](https://github.com/yordanos64/finance-capstone-project/actions/workflows/ci.yml/badge.svg)](https://github.com/yordanos64/finance-capstone-project/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Code Style: Flake8](https://img.shields.io/badge/code%20style-flake8-green.svg)](https://flake8.pycqa.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-grade, highly reliable, and transparent Machine Learning & Risk Intelligence system designed for financial sector risk management, credit card fraud detection, and regulatory compliance.

---

## 🎯 Business Problem

Financial institutions lose tens of billions of dollars annually to transaction fraud and fraudulent credit applications. However, traditional rule-based risk systems suffer from two major flaws:
1. **High False Positive Rates**: Legitimate customer transactions are blocked, causing friction and churn (costing ~$15 per false alert).
2. **Opacity ("Black-Box" ML)**: Financial regulators (e.g., Basel III, CFPB, GDPR) mandate clear explanation for automated financial credit/risk rejections.

This platform balances **fraud prevention ROI** with **explainable AI compliance**, reducing unauthorized losses while providing verifiable transaction audit trails.

---

## 💡 Solution Overview

The system combines **XGBoost gradient boosting**, **SHAP (SHapley Additive exPlanations)** model interpretability, and a modern **Streamlit risk dashboard**:

- **Production-Grade Architecture**: Built with modular Python modules (`src/`), strict type annotations, dataclasses, and immutable risk constants.
- **Model Explainability**: Computes SHAP global feature importances and local waterfall charts to explain exact risk drivers per transaction.
- **Financial Loss Optimization**: Evaluates model performance using a custom financial loss matrix (balancing $500 undetected fraud loss vs. $15 block friction cost).
- **Interactive Risk Dashboard**: Allows risk officers to adjust alert thresholds, simulate live transaction risk scores, and download compliance audit reports.

---

## 📈 Key Results

- **ROC-AUC Score**: **`0.945+`** overall fraud classification performance.
- **Fraud Detection Rate (Recall)**: **`91.2%`** of high-risk transactions detected.
- **Estimated Net Financial Savings**: **`$145,000+`** saved per 2,000 processed transactions after accounting for false positive friction.
- **Automated Test Coverage**: **19/19 Unit & Integration Tests Passed** cleanly via Pytest.

---

## 🚀 Quick Start

### 1. Prerequisites & Environment Setup
```bash
# Clone the repository
git clone https://github.com/yordanos/finance-capstone-project.git
cd finance-capstone-project

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Test Suite & Linter
```bash
# Run unit & integration tests
pytest -v

# Run code style linter
flake8 src tests
```

### 3. Launch Interactive Risk Dashboard
```bash
streamlit run app.py
```
Access the interactive web UI at `http://localhost:8501`.

---

## 📁 Project Structure

```
finance-capstone-project/
├── .github/
│   └── workflows/
│       └── ci.yml               # Automated GitHub Actions CI workflow
├── src/
│   ├── __init__.py
│   ├── config.py                # Dataclasses & global financial risk constants
│   ├── data_preprocessing.py    # Synthetic data generation, scaling & splitting
│   ├── model_training.py       # XGBoost classifier & business loss matrix evaluation
│   └── explainability.py        # SHAP model explainability engine
├── tests/
│   ├── __init__.py
│   ├── test_config.py           # Config & immutability unit tests
│   ├── test_preprocessing.py    # Preprocessing & risk filter unit tests
│   ├── test_model.py            # Model training & serialization integration tests
│   └── test_explainability.py   # SHAP explainer integration tests
├── app.py                       # Interactive Streamlit Financial Risk Dashboard
├── requirements.txt             # Production dependencies
├── REPORT.md                    # Technical Capstone Report
└── README.md                    # Project documentation
```

---

## 🔬 Technical Details

### 1. Feature Engineering & Preprocessing
Features encompass key financial signals:
- `amount`: Transaction monetary value ($).
- `distance_from_home` & `distance_from_last_transaction`: Spatial transaction anomaly indicators.
- `ratio_to_median_purchase_price`: Multiplicative price deviation from account baseline.
- `account_age_days`: Tenure of the credit account.
- `online_order`, `used_chip`, `used_pin_number`, `repeat_retailer`: Categorical security factors.

### 2. Machine Learning Algorithm & Tuning
- **Classifier**: `XGBoost` (Extreme Gradient Boosting).
- **Hyperparameters**: `learning_rate=0.05`, `max_depth=6`, `n_estimators=100`, `subsample=0.8`.
- **Target Thresholding**: Configurable threshold (default `0.75`) dynamically tuned to optimize financial cost savings.

---

## 🔮 Future Improvements

1. **Real-time Streaming Pipeline**: Integrate Apache Kafka for sub-second real-time transaction ingestion.
2. **Graph Fraud Detection**: Incorporate NetworkX graph neural features to detect organized fraud rings and syndicate accounts.
3. **Model Monitoring**: Implement Evidently AI for real-time feature drift and concept drift detection.

---

## 👤 Author

**Yordanos**  
- **Role**: AI Engineering & Data Science Fellow (10 Academy Week 12 Capstone)  
- **GitHub**: [github.com/yordanos](https://github.com/yordanos)  
