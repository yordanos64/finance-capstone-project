import pytest
import pandas as pd
import numpy as np
from src.data_preprocessing import (
    generate_synthetic_transactions,
    DataPreprocessor
)

def test_generate_synthetic_transactions():
    df = generate_synthetic_transactions(n_samples=100, random_state=42)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 100
    assert "is_fraud" in df.columns
    assert set(df["is_fraud"].unique()).issubset({0, 1})

def test_data_preprocessor_fit_transform():
    df = generate_synthetic_transactions(n_samples=50, random_state=42)
    preprocessor = DataPreprocessor()
    transformed_df = preprocessor.fit_transform(df)
    
    assert preprocessor.is_fitted is True
    assert len(transformed_df) == 50
    # Mean of scaled amount should be close to 0
    assert np.isclose(transformed_df["amount"].mean(), 0.0, atol=1e-1)

def test_data_preprocessor_unfitted_transform_raises():
    df = generate_synthetic_transactions(n_samples=10, random_state=42)
    preprocessor = DataPreprocessor()
    with pytest.raises(RuntimeError, match="DataPreprocessor must be fitted"):
        preprocessor.transform(df)

def test_data_preprocessor_split_data():
    df = generate_synthetic_transactions(n_samples=100, random_state=42)
    X_train, X_test, y_train, y_test = DataPreprocessor.split_data(df, test_size=0.2)
    
    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20

def test_filter_high_risk_assets():
    df = pd.DataFrame({"amount": [10.0, 50.0, 100.0, 200.0]})
    risk_scores = np.array([0.1, 0.5, 0.75, 0.9])
    
    high_risk_df = DataPreprocessor.filter_high_risk_assets(df, risk_scores, threshold=0.75)
    assert len(high_risk_df) == 2
    assert (high_risk_df["risk_score"] >= 0.75).all()

def test_filter_high_risk_assets_empty_dataframe():
    df = pd.DataFrame(columns=["amount"])
    high_risk_df = DataPreprocessor.filter_high_risk_assets(df, np.array([]), threshold=0.75)
    assert high_risk_df.empty
