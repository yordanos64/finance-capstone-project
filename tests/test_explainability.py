import pytest
import pandas as pd
import numpy as np
from src.data_preprocessing import generate_synthetic_transactions, DataPreprocessor
from src.model_training import FinancialRiskModel
from src.explainability import ModelExplainer

@pytest.fixture
def trained_pipeline():
    df = generate_synthetic_transactions(n_samples=150, random_state=42)
    preprocessor = DataPreprocessor()
    transformed_df = preprocessor.fit_transform(df)
    X_train, X_test, y_train, y_test = DataPreprocessor.split_data(transformed_df)
    
    model = FinancialRiskModel()
    model.fit(X_train, y_train)
    return model, X_test

def test_model_explainer_initialization(trained_pipeline):
    model, X_test = trained_pipeline
    explainer = ModelExplainer(model)
    assert explainer.explainer is not None

def test_model_explainer_unfitted_raises():
    unfitted_model = FinancialRiskModel()
    with pytest.raises(RuntimeError, match="requires a trained FinancialRiskModel"):
        ModelExplainer(unfitted_model)

def test_global_feature_importance(trained_pipeline):
    model, X_test = trained_pipeline
    explainer = ModelExplainer(model)
    importance_df = explainer.global_feature_importance(X_test)

    assert isinstance(importance_df, pd.DataFrame)
    assert list(importance_df.columns) == ["feature", "shap_importance"]
    assert len(importance_df) == X_test.shape[1]
    assert (importance_df["shap_importance"] >= 0).all()

def test_explain_instance(trained_pipeline):
    model, X_test = trained_pipeline
    explainer = ModelExplainer(model)
    single_instance = X_test.iloc[[0]]

    explanation = explainer.explain_instance(single_instance)

    assert "base_value" in explanation
    assert "fraud_probability" in explanation
    assert "feature_contributions" in explanation
    assert len(explanation["feature_contributions"]) == X_test.shape[1]
