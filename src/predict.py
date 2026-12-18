"""Inference helpers for the Weather-Related Disease Predictor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

BASE_FEATURES = [
    "Age",
    "Gender",
    "Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
]


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load the clean compressed joblib bundle and optional metrics."""
    import joblib

    artifacts_dir = Path(artifacts_dir)
    bundle_path = artifacts_dir / "model_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Missing {bundle_path}. Run `python -m src.train` first."
        )

    bundle = joblib.load(bundle_path)
    metrics_path = artifacts_dir / "metrics.json"
    bundle["metrics"] = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else None
    )
    return bundle


def predict_disease(record: dict[str, Any], bundle: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
    """Predict disease and top-k class probabilities for a single patient record.

    Note: ``Humidity`` must be provided as a fraction in [0.0, 1.0] (matching the dataset).
    """
    import numpy as np
    import pandas as pd

    feature_cols: list[str] = bundle["feature_columns"]
    missing = [col for col in feature_cols if col not in record]
    if missing:
        raise ValueError(f"Missing required feature(s): {', '.join(missing)}")

    row_df = pd.DataFrame([{col: float(record[col]) for col in feature_cols}])[feature_cols]
    model = bundle["model"]
    classes = list(bundle["classes"])

    probs = np.asarray(model.predict_proba(row_df)[0], dtype=float)
    top_indices = np.argsort(probs)[::-1][:top_k]

    top_predictions = [
        {"disease": str(classes[i]), "probability": round(float(probs[i]) * 100.0, 1)}
        for i in top_indices
    ]

    return {
        "disease": top_predictions[0]["disease"],
        "confidence": top_predictions[0]["probability"],
        "top_predictions": top_predictions,
    }
