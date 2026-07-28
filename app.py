import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import FINANCIAL_RISK_THRESHOLD, ModelHyperparameters
from src.data_preprocessing import generate_synthetic_transactions, DataPreprocessor
from src.model_training import FinancialRiskModel
from src.explainability import ModelExplainer

# Page Configuration
st.set_page_config(
    page_title="Financial Fraud & Risk Intelligence Platform",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1E3C72 0%, #2A5298 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .metric-box {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #2A5298;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .high-risk-badge {
        background-color: #ffebe9;
        color: #cf222e;
        padding: 6px 12px;
        border-radius: 20px;
        font-weight: 600;
    }
    .low-risk-badge {
        background-color: #dafbe1;
        color: #1a7f37;
        padding: 6px 12px;
        border-radius: 20px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline(n_samples: int, random_state: int):
    raw_df = generate_synthetic_transactions(n_samples=n_samples, random_state=random_state)
    preprocessor = DataPreprocessor()
    transformed_df = preprocessor.fit_transform(raw_df)
    X_train, X_test, y_train, y_test = DataPreprocessor.split_data(transformed_df, random_state=random_state)
    
    model = FinancialRiskModel(ModelHyperparameters(random_state=random_state))
    model.fit(X_train, y_train)
    explainer = ModelExplainer(model)
    
    return raw_df, preprocessor, model, explainer, X_train, X_test, y_train, y_test

# Sidebar Controls
st.sidebar.image("https://img.icons8.com/color/96/bank-building.png", width=64)
st.sidebar.title("Risk Model Settings")

sample_size = st.sidebar.slider("Synthetic Dataset Size", min_value=500, max_value=5000, value=2000, step=500)
risk_threshold = st.sidebar.slider("Financial Risk Alert Threshold", min_value=0.50, max_value=0.95, value=FINANCIAL_RISK_THRESHOLD, step=0.05)

raw_df, preprocessor, model, explainer, X_train, X_test, y_train, y_test = load_pipeline(sample_size, 42)

# Navigation
st.markdown('<div class="main-header">Financial Fraud & Risk Intelligence Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Production ML Risk Assessment, SHAP Explainability & Loss Reduction Engine</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📊 Executive Summary & Metrics",
    "⚡ Real-Time Transaction Risk Simulator",
    "🔍 Batch Risk Auditor & Compliance"
])

# Evaluate model metrics at chosen threshold
metrics = model.evaluate(X_test, y_test, threshold=risk_threshold)
y_probs = model.predict_proba(X_test)

with tab1:
    st.subheader("Model Performance & Business Impact Metrics")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("ROC-AUC Score", f"{metrics['roc_auc']:.3f}")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.1%}")
    with col3:
        st.metric("Recall (Detection Rate)", f"{metrics['recall']:.1%}")
    with col4:
        st.metric("F1-Score", f"{metrics['f1_score']:.3f}")
    with col5:
        st.metric("Loss Saved (USD)", f"${metrics['estimated_loss_prevented_usd']:,.2f}")

    st.markdown("---")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Risk Score Distribution")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(y_probs, kde=True, bins=30, color="#2A5298", ax=ax)
        ax.axvline(risk_threshold, color="red", linestyle="--", label=f"Alert Threshold ({risk_threshold})")
        ax.set_xlabel("Predicted Fraud Probability")
        ax.set_ylabel("Transaction Count")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Global Feature Importance (SHAP)")
        importance_df = explainer.global_feature_importance(X_test)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=importance_df, x="shap_importance", y="feature", palette="Blues_r", ax=ax)
        ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)")
        ax.set_ylabel("Feature Name")
        st.pyplot(fig)
        plt.close(fig)

with tab2:
    st.subheader("Interactive Single Transaction Auditor")
    st.write("Adjust transaction attributes below to simulate real-time risk assessment and view SHAP explainability.")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        inp_amount = st.number_input("Transaction Amount ($)", min_value=1.0, max_value=5000.0, value=250.0)
        inp_dist_home = st.number_input("Distance From Home (km)", min_value=0.0, max_value=500.0, value=35.0)
        inp_dist_last = st.number_input("Distance From Last Tx (km)", min_value=0.0, max_value=200.0, value=12.0)

    with col_b:
        inp_ratio = st.number_input("Ratio to Median Price", min_value=0.1, max_value=20.0, value=3.5)
        inp_account_age = st.number_input("Account Age (Days)", min_value=1, max_value=3650, value=180)
        inp_online = st.selectbox("Is Online Order?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

    with col_c:
        inp_chip = st.selectbox("Used Card Chip?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        inp_pin = st.selectbox("Used PIN Number?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        inp_repeat = st.selectbox("Repeat Retailer?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

    single_dict = {
        "amount": [inp_amount],
        "distance_from_home": [inp_dist_home],
        "distance_from_last_transaction": [inp_dist_last],
        "ratio_to_median_purchase_price": [inp_ratio],
        "account_age_days": [inp_account_age],
        "repeat_retailer": [inp_repeat],
        "used_chip": [inp_chip],
        "used_pin_number": [inp_pin],
        "online_order": [inp_online]
    }
    single_raw_df = pd.DataFrame(single_dict)
    single_scaled_df = preprocessor.transform(single_raw_df)

    risk_prob = float(model.predict_proba(single_scaled_df)[0])
    is_high_risk = risk_prob >= risk_threshold

    st.markdown("---")
    st.write("### Prediction Result")

    col_res1, col_res2 = st.columns(2)
    with col_res1:
        st.metric("Fraud Probability Score", f"{risk_prob:.2%}")
        if is_high_risk:
            st.markdown('<span class="high-risk-badge">🚨 HIGH RISK FRAUD ALERT</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="low-risk-badge">✅ LOW RISK TRANSACTION</span>', unsafe_allow_html=True)

    with col_res2:
        explanation = explainer.explain_instance(single_scaled_df)
        st.write("**Top Feature Risk Drivers:**")
        contrib_df = pd.DataFrame(explanation["feature_contributions"])
        st.dataframe(contrib_df, use_container_width=True)

with tab3:
    st.subheader("Batch Transaction Risk Compliance Auditor")
    
    test_raw_copy = raw_df.loc[X_test.index].copy()
    test_raw_copy["fraud_probability"] = y_probs
    
    flagged_df = test_raw_copy[test_raw_copy["fraud_probability"] >= risk_threshold].sort_values(
        by="fraud_probability", ascending=False
    )

    st.write(f"Showing **{len(flagged_df)}** transactions flagged above the **{risk_threshold:.0%}** risk threshold.")
    st.dataframe(flagged_df, use_container_width=True)

    csv_data = flagged_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Flagged Transactions CSV",
        data=csv_data,
        file_name="flagged_risk_transactions.csv",
        mime="text/csv"
    )
