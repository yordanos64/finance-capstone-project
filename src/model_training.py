from typing import Dict, Any
import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.config import ModelHyperparameters, BusinessLossConfig

class FinancialRiskModel:
    """Production financial fraud detection model wrapper utilizing XGBoost."""

    def __init__(
        self,
        hyperparams: ModelHyperparameters = ModelHyperparameters(),
        loss_config: BusinessLossConfig = BusinessLossConfig()
    ) -> None:
        self.hyperparams = hyperparams
        self.loss_config = loss_config
        self.model = XGBClassifier(
            learning_rate=self.hyperparams.learning_rate,
            max_depth=self.hyperparams.max_depth,
            n_estimators=self.hyperparams.n_estimators,
            subsample=self.hyperparams.subsample,
            colsample_bytree=self.hyperparams.colsample_bytree,
            random_state=self.hyperparams.random_state,
            eval_metric="logloss"
        )
        self.is_trained: bool = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "FinancialRiskModel":
        """Trains XGBoost model on financial features."""
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Returns risk probabilities for financial transactions (class 1: is_fraud)."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before predicting probabilities.")
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predicts binary fraud class based on target probability threshold."""
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Calculates classification metrics and financial loss savings."""
        probs = self.predict_proba(X_test)
        preds = (probs >= threshold).astype(int)

        accuracy = accuracy_score(y_test, preds)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        roc_auc = roc_auc_score(y_test, probs)

        # Calculate Financial Cost matrix
        fn = np.sum((y_test == 1) & (preds == 0))
        fp = np.sum((y_test == 0) & (preds == 1))
        tp = np.sum((y_test == 1) & (preds == 1))

        estimated_loss_prevented = (tp * self.loss_config.false_negative_cost) - (fp * self.loss_config.false_positive_cost)

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "true_positives": int(tp),
            "estimated_loss_prevented_usd": float(estimated_loss_prevented)
        }

    def save_model(self, filepath: str) -> None:
        """Serializes model artifact to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({"model": self.model, "hyperparams": self.hyperparams}, filepath)

    def load_model(self, filepath: str) -> "FinancialRiskModel":
        """Loads serialized model artifact from disk."""
        data = joblib.load(filepath)
        self.model = data["model"]
        self.hyperparams = data.get("hyperparams", self.hyperparams)
        self.is_trained = True
        return self
