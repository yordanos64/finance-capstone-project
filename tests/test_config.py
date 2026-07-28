import pytest
from src.config import (
    ModelHyperparameters,
    DatasetConfig,
    BusinessLossConfig,
    FINANCIAL_RISK_THRESHOLD,
    DEFAULT_RANDOM_STATE
)

def test_config_constants():
    assert FINANCIAL_RISK_THRESHOLD == 0.75
    assert DEFAULT_RANDOM_STATE == 42

def test_model_hyperparameters_defaults():
    params = ModelHyperparameters()
    assert params.learning_rate == 0.05
    assert params.max_depth == 6
    assert params.n_estimators == 100
    assert params.target_column == "is_fraud"

def test_model_hyperparameters_immutability():
    params = ModelHyperparameters()
    with pytest.raises(AttributeError):
        params.learning_rate = 0.1  # Dataclass is frozen

def test_dataset_config():
    config = DatasetConfig()
    assert "amount" in config.numeric_features
    assert "online_order" in config.categorical_features
    assert config.target_feature == "is_fraud"

def test_business_loss_config():
    loss = BusinessLossConfig()
    assert loss.false_negative_cost == 500.0
    assert loss.false_positive_cost == 15.0
