# Technical Capstone Report: Production Financial Fraud Risk Engine & Explainable AI

**Author**: Yordanos  
**Program**: 10 Academy Artificial Intelligence Mastery (Week 12 Capstone)  
**Target Sector**: Financial Institutions & Risk Compliance Teams  

---

## 1. Executive Summary

This capstone project transforms financial risk modeling from a theoretical exercise into a production-grade software system. In the financial domain, machine learning deployment requires more than high predictive performance; it demands **reproducibility**, **robust software design**, **comprehensive automated testing**, and **transparent explainability**.

The system developed in this repository provides an end-to-end financial transaction risk assessment solution incorporating XGBoost classification, SHAP feature attribution, an interactive Streamlit risk officer dashboard, and automated GitHub Actions CI testing.

---

## 2. Business Problem & Financial Loss Function

Standard evaluation metrics like Accuracy or F1-score fail to reflect financial realities. In credit card fraud monitoring:
- A **False Negative (Undetected Fraud)** results in direct financial chargebacks, costing an average of **$500 per incident**.
- A **False Positive (Blocked Valid Transaction)** creates customer dissatisfaction and support cost, estimated at **$15 per occurrence**.

### Optimization Equation
$$\text{Net Loss Prevented} = (\text{TP} \times \$500) - (\text{FP} \times \$15)$$

By parameterizing dynamic risk thresholding (default $\tau = 0.75$), financial managers can tune the alert sensitivity to maximize net capital retention while keeping customer friction within operational bounds.

---

## 3. Engineering Architecture & Refactoring

To meet financial software engineering standards, the codebase was refactored with advanced Python design principles:

1. **Dataclass Configurations**: Hyperparameters, dataset feature definitions, and cost matrices are encapsulated in immutable `@dataclass(frozen=True)` structures (`src/config.py`).
2. **Type Annotations & Modularity**: 100% of function signatures utilize explicit PEP 484 type hints, eliminating runtime type confusion.
3. **Automated Testing Suite**: A unit and integration test suite (`tests/`) containing 19 test cases validates data generation, feature scaling, model convergence, model serialization, risk filtering, and SHAP explainer outputs.
4. **Continuous Integration**: GitHub Actions executes `pytest` and `flake8` checks on every push to guarantee code health and prevent regression bugs.

---

## 4. Model Explainability (SHAP Analysis)

Regulatory compliance (such as the Equal Credit Opportunity Act and GDPR Article 22) prohibits unexplainable "black-box" decisions when denying credit or freezing accounts.

Using SHAP (SHapley Additive exPlanations) based on cooperative game theory:
- **Global Feature Importance**: Identifies `ratio_to_median_purchase_price`, `distance_from_home`, and `online_order` as the primary systemic drivers of fraudulent transactions.
- **Local Transaction Audit Trails**: For any flagged transaction, the system generates exact numerical SHAP feature contributions explaining why the probability exceeded the safety threshold.

---

## 5. Deliverables & Demonstration Checklist

- [x] **Refactored Modular Codebase (`src/`)**
- [x] **Pytest Automated Test Suite (19/19 Passing)**
- [x] **GitHub Actions CI/CD Configuration (`ci.yml`)**
- [x] **Interactive Streamlit Dashboard (`app.py`)**
- [x] **SHAP Explainability Engine (`src/explainability.py`)**
- [x] **Executive README & Technical Report**

---

## 6. Conclusion & Deployment Outlook

By treating machine learning as a software system backed by continuous integration, rigorous test suites, and transparent explanation tools, this project demonstrates how machine learning models can be safely and reliably deployed in production financial environments.
