from typing import Dict, Any, List
import numpy as np
import pandas as pd
import shap
from src.model_training import FinancialRiskModel

class ModelExplainer:
    """Provides SHAP model interpretability for financial compliance and auditability."""

    def __init__(self, risk_model: FinancialRiskModel) -> None:
        if not risk_model.is_trained:
            raise RuntimeError("ModelExplainer requires a trained FinancialRiskModel.")
        self.risk_model = risk_model
        self.explainer = shap.TreeExplainer(risk_model.model)

    def get_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Computes raw SHAP values matrix for input feature matrix X."""
        shap_vals = self.explainer.shap_values(X)
        if isinstance(shap_vals, list):
            return shap_vals[1]  # Return class 1 (fraud) SHAP values if binary output list
        return shap_vals

    def global_feature_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        """Calculates global mean absolute SHAP value importance per feature."""
        shap_matrix = self.get_shap_values(X)
        mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
        
        importance_df = pd.DataFrame({
            "feature": X.columns,
            "shap_importance": mean_abs_shap
        }).sort_values(by="shap_importance", ascending=False).reset_index(drop=True)
        
        return importance_df

    def explain_instance(self, single_row_df: pd.DataFrame) -> Dict[str, Any]:
        """Explains individual transaction risk score with feature contributions."""
        if len(single_row_df) != 1:
            raise ValueError("explain_instance expects a single-row DataFrame.")
            
        shap_vals = self.get_shap_values(single_row_df)[0]
        base_value = float(self.explainer.expected_value)
        if isinstance(self.explainer.expected_value, np.ndarray):
            base_value = float(self.explainer.expected_value[0])

        contributions = []
        for col_name, col_val, s_val in zip(single_row_df.columns, single_row_df.iloc[0], shap_vals):
            contributions.append({
                "feature": col_name,
                "value": float(col_val),
                "shap_contribution": float(s_val)
            })

        contributions.sort(key=lambda x: abs(x["shap_contribution"]), reverse=True)

        return {
            "base_value": base_value,
            "fraud_probability": float(self.risk_model.predict_proba(single_row_df)[0]),
            "feature_contributions": contributions
        }
