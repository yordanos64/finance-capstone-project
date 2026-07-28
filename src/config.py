from dataclasses import dataclass, field
from typing import List

# Strict financial risk constants
FINANCIAL_RISK_THRESHOLD: float = 0.75
DEFAULT_RANDOM_STATE: int = 42

@dataclass(frozen=True)
class ModelHyperparameters:
    """Dataclass holding XGBoost ML model hyperparameters."""
    learning_rate: float = 0.05
    max_depth: int = 6
    n_estimators: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    target_column: str = "is_fraud"
    random_state: int = DEFAULT_RANDOM_STATE

@dataclass(frozen=True)
class DatasetConfig:
    """Dataclass defining financial transaction dataset feature names."""
    numeric_features: List[str] = field(default_factory=lambda: [
        "amount",
        "distance_from_home",
        "distance_from_last_transaction",
        "ratio_to_median_purchase_price",
        "account_age_days"
    ])
    categorical_features: List[str] = field(default_factory=lambda: [
        "repeat_retailer",
        "used_chip",
        "used_pin_number",
        "online_order"
    ])
    target_feature: str = "is_fraud"

@dataclass(frozen=True)
class BusinessLossConfig:
    """Financial impact assessment cost matrix parameters."""
    false_negative_cost: float = 500.0  # Average cost of undetected fraud
    false_positive_cost: float = 15.0   # Friction cost of block / customer contact
