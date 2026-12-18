"""MLflow pyfunc wrapper that ships the fitted pipeline together with its decision threshold.

Batch inference (Milestone 3) only needs `mlflow.pyfunc.load_model("models:/...@champion")`
and `.predict(features_df)`: it gets back `prediction` (0/1) and `prediction_proba` without
knowing the model family, hyperparameters or the profit-tuned threshold.
"""

from __future__ import annotations

import mlflow.pyfunc
import pandas as pd


class ChurnClassifier(mlflow.pyfunc.PythonModel):
    """Fitted scikit-learn pipeline + business-profit decision threshold."""

    def __init__(self, pipeline, threshold: float, feature_columns: list[str]):
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.feature_columns = list(feature_columns)

    def predict_proba(self, model_input: pd.DataFrame):
        return self.pipeline.predict_proba(model_input[self.feature_columns])[:, 1]

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        proba = self.predict_proba(model_input)
        return pd.DataFrame(
            {
                "prediction": (proba >= self.threshold).astype("int64"),
                "prediction_proba": proba.astype("float64"),
            },
            index=model_input.index,
        )
