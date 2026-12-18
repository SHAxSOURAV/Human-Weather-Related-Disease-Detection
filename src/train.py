"""Reproducible, leak-free training script for Weather-Related Disease Prediction.

Fixes bugs present in the original notebook and app:
- Fixes the Humidity scale mismatch (dataset stores 0.0-1.0 fraction, not 0-100%).
- Fixes ``df=drop_columns = [...]`` overwrite bug in the original notebook.
- Drops constant zero-variance columns cleanly.
- Trains a RandomForestClassifier on raw features (scale-invariant; no scaler leakage).
- Evaluates with stratified split + 5-fold stratified cross-validation.
- Saves a single compressed ``artifacts/model_bundle.joblib`` and ``artifacts/metrics.json``.

Usage:
    python -m src.train
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from src.predict import ARTIFACTS_DIR, BASE_FEATURES, PROJECT_ROOT

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "weather_disease.csv"
TARGET_COLUMN = "prognosis"


def train(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    n_estimators: int = 200,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """Train, cross-validate, evaluate, and save the compressed model bundle."""
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

    data_path = Path(data_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    # Drop constant columns (zero variance)
    constant_cols = [c for c in df.columns if c != TARGET_COLUMN and df[c].nunique() <= 1]
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN and c not in constant_cols]
    symptom_cols = [c for c in feature_cols if c not in BASE_FEATURES]

    X = df[feature_cols].astype(float)
    y = df[TARGET_COLUMN].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=18,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=("accuracy", "f1_macro"),
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    classes = [str(c) for c in model.classes_]
    test_roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"))

    metrics = {
        "model_type": "RandomForestClassifier",
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "num_features": int(len(feature_cols)),
        "dropped_constant_columns": constant_cols,
        "num_classes": int(len(classes)),
        "classes": classes,
        "cv_5fold": {
            "accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 4),
            "f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
        },
        "test": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "roc_auc_ovr_macro": round(test_roc_auc, 4),
        },
    }

    bundle = {
        "model": model,
        "feature_columns": feature_cols,
        "symptom_columns": symptom_cols,
        "classes": classes,
    }

    joblib.dump(bundle, artifacts_dir / "model_bundle.joblib", compress=3)
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    bundle_mb = (artifacts_dir / "model_bundle.joblib").stat().st_size / (1024 * 1024)
    print(f"Saved model_bundle.joblib ({bundle_mb:.2f} MB) and metrics.json to {artifacts_dir}")
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Weather-Related Disease classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--n-estimators", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_path=args.data,
        artifacts_dir=args.artifacts,
        n_estimators=args.n_estimators,
    )
