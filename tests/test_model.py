import pytest
import os
import tempfile
import pandas as pd
import numpy as np
from src.data_preprocessing import generate_synthetic_transactions, DataPreprocessor
from src.model_training import FinancialRiskModel

@pytest.fixture
def sample_dataset():
    df = generate_synthetic_transactions(n_samples=200, random_state=42)
    preprocessor = DataPreprocessor()
    transformed_df = preprocessor.fit_transform(df)
    return DataPreprocessor.split_data(transformed_df)

def test_financial_risk_model_training(sample_dataset):
    X_train, X_test, y_train, y_test = sample_dataset
    model = FinancialRiskModel()
    model.fit(X_train, y_train)

    assert model.is_trained is True

    probs = model.predict_proba(X_test)
    assert len(probs) == len(X_test)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    preds = model.predict(X_test, threshold=0.5)
    assert set(preds).issubset({0, 1})

def test_financial_risk_model_unfitted_raises():
    model = FinancialRiskModel()
    df = pd.DataFrame({"feat1": [1, 2]})
    with pytest.raises(RuntimeError, match="Model must be trained"):
        model.predict_proba(df)

def test_financial_risk_model_evaluate(sample_dataset):
    X_train, X_test, y_train, y_test = sample_dataset
    model = FinancialRiskModel()
    model.fit(X_train, y_train)

    metrics = model.evaluate(X_test, y_test, threshold=0.5)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "roc_auc" in metrics
    assert "estimated_loss_prevented_usd" in metrics
    assert metrics["roc_auc"] >= 0.5  # Model performs better than random guessing

def test_financial_risk_model_save_and_load(sample_dataset):
    X_train, X_test, y_train, y_test = sample_dataset
    model = FinancialRiskModel()
    model.fit(X_train, y_train)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.joblib")
        model.save_model(model_path)

        assert os.path.exists(model_path)

        loaded_model = FinancialRiskModel()
        loaded_model.load_model(model_path)

        assert loaded_model.is_trained is True
        orig_probs = model.predict_proba(X_test)
        loaded_probs = loaded_model.predict_proba(X_test)
        np.testing.assert_array_almost_equal(orig_probs, loaded_probs)
