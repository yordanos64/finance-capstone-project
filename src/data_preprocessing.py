from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.config import DatasetConfig, DEFAULT_RANDOM_STATE

def generate_synthetic_transactions(
    n_samples: int = 2000,
    random_state: int = DEFAULT_RANDOM_STATE
) -> pd.DataFrame:
    """
    Generates a deterministic, synthetic financial transaction dataset for fraud risk modelling.
    """
    np.random.seed(random_state)
    
    amount = np.random.exponential(scale=75.0, size=n_samples) + 1.0
    distance_from_home = np.random.exponential(scale=15.0, size=n_samples)
    distance_from_last_transaction = np.random.exponential(scale=5.0, size=n_samples)
    ratio_to_median_purchase_price = np.random.gamma(shape=2.0, scale=1.0, size=n_samples)
    account_age_days = np.random.randint(30, 3650, size=n_samples)
    
    repeat_retailer = np.random.choice([0, 1], size=n_samples, p=[0.2, 0.8])
    used_chip = np.random.choice([0, 1], size=n_samples, p=[0.3, 0.7])
    used_pin_number = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    online_order = np.random.choice([0, 1], size=n_samples, p=[0.4, 0.6])
    
    # Fraud probability logit calculation based on financial risk indicators
    logit = (
        -4.5
        + 0.015 * amount
        + 0.08 * distance_from_home
        + 0.12 * distance_from_last_transaction
        + 1.2 * ratio_to_median_purchase_price
        + 1.5 * online_order
        - 1.8 * used_pin_number
        - 0.5 * used_chip
    )
    
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (np.random.rand(n_samples) < prob).astype(int)
    
    df = pd.DataFrame({
        "amount": np.round(amount, 2),
        "distance_from_home": np.round(distance_from_home, 2),
        "distance_from_last_transaction": np.round(distance_from_last_transaction, 2),
        "ratio_to_median_purchase_price": np.round(ratio_to_median_purchase_price, 2),
        "account_age_days": account_age_days,
        "repeat_retailer": repeat_retailer,
        "used_chip": used_chip,
        "used_pin_number": used_pin_number,
        "online_order": online_order,
        "is_fraud": is_fraud
    })
    
    return df

class DataPreprocessor:
    """Preprocesses financial features and scales numeric distributions."""

    def __init__(self, config: DatasetConfig = DatasetConfig()) -> None:
        self.config = config
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fits scaler on numeric features and transforms dataframe."""
        df_copy = df.copy()
        numeric_cols = self.config.numeric_features
        df_copy[numeric_cols] = self.scaler.fit_transform(df_copy[numeric_cols])
        self.is_fitted = True
        return df_copy

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms dataframe using fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor must be fitted before transform.")
        df_copy = df.copy()
        numeric_cols = self.config.numeric_features
        df_copy[numeric_cols] = self.scaler.transform(df_copy[numeric_cols])
        return df_copy

    @staticmethod
    def split_data(
        df: pd.DataFrame,
        target_column: str = "is_fraud",
        test_size: float = 0.2,
        random_state: int = DEFAULT_RANDOM_STATE
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Splits feature matrix X and target vector y into train/test sets."""
        X = df.drop(columns=[target_column])
        y = df[target_column]
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    @staticmethod
    def filter_high_risk_assets(
        df: pd.DataFrame,
        risk_scores: np.ndarray,
        threshold: float = 0.75
    ) -> pd.DataFrame:
        """Utility function to filter transactions exceeding the financial risk threshold."""
        if df.empty:
            return df.copy()
        df_copy = df.copy()
        df_copy["risk_score"] = risk_scores
        return df_copy[df_copy["risk_score"] >= threshold]
