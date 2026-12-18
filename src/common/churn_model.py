"""MLflow pyfunc wrapper for the churn model (Milestone 2 output, Milestone 3 input).

The registered model is this wrapper, not the bare scikit-learn pipeline, so that the
decision threshold travels with the model:

    model = mlflow.pyfunc.load_model("models:/corptech_employee_churn@champion")
    scored = model.predict(features_df)   # -> columns: prediction, prediction_proba

Batch inference does not need to know the model family, its hyperparameters or the
threshold. This module only imports pandas and mlflow, so a loaded model does not pull
in Spark or Feast.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlflow.pyfunc
import numpy as np
import pandas as pd

PREDICTION_COLUMN = "prediction"
PROBA_COLUMN = "prediction_proba"


def prepare_features(
    df: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str]
) -> pd.DataFrame:
    """Select model inputs in a fixed order with fixed dtypes.

    Numeric columns become float64 (Feast returns some as Int64, Spark as long) and
    categorical columns become plain strings, so the logged MLflow signature matches
    what training and inference pass in. Missing values stay NaN; the pipeline imputes them.
    """
    missing = [c for c in (*numeric, *categorical) if c not in df.columns]
    if missing:
        raise KeyError(f"missing model input columns: {missing}")
    out = pd.DataFrame(index=df.index)
    for col in numeric:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in categorical:
        out[col] = df[col].astype("object").where(df[col].notna(), None)
    return out


class ChurnModel(mlflow.pyfunc.PythonModel):
    """Fitted scikit-learn pipeline + profit-optimal threshold."""

    def __init__(
        self,
        pipeline,
        threshold: float,
        numeric_features: Sequence[str],
        categorical_features: Sequence[str],
    ) -> None:
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = prepare_features(df, self.numeric_features, self.categorical_features)
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, context, model_input, params=None):  # noqa: ARG002 (MLflow API)
        proba = self.predict_proba(pd.DataFrame(model_input))
        return pd.DataFrame(
            {
                PREDICTION_COLUMN: (proba >= self.threshold).astype("int32"),
                PROBA_COLUMN: proba.astype("float64"),
            }
        )
