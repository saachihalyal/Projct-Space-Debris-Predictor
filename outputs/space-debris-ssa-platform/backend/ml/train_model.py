"""
Train the SSA conjunction-risk classifier.

Trains a scikit-learn HistGradientBoostingClassifier on the event-grouped
prepared dataset (train.csv / valid.csv produced by prepare_dataset.py).

Outputs:
  backend/models/risk_classifier.joblib   : trained model + target encoding
  backend/models/model_metadata.json      : model name, version, dataset, features, metrics placeholder
  backend/models/model_metrics.json       : evaluation metrics (written by evaluate_model.py)

Training is an OFFLINE/DEVELOPMENT operation. It is NOT run at server startup.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

from FEATURE_SCHEMA import CLASS_ORDER, class_thresholds, esa_columns, feature_names, LEAKAGE_COLUMNS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # backend/
DEFAULT_PROCESSED_DIR = os.path.join(HERE, "processed")
DEFAULT_MODEL_DIR = os.path.join(ROOT, "models")

SEED = 42
MODEL_VERSION = "1.0.0"
MODEL_NAME = "SSA Conjunction Risk Classifier"

# label string -> int for the classifier
LABEL_TO_IDX = {label: i for i, label in enumerate(CLASS_ORDER)}


def load_csv(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load prepared CSV into X (float features), y (int labels), groups (event_id)."""
    feature_cols = esa_columns()
    X_list: list[list[float]] = []
    y_list: list[int] = []
    groups: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            feats = []
            for col in feature_cols:
                v = row.get(col)
                try:
                    feats.append(float(v))
                except (ValueError, TypeError):
                    feats.append(math.nan)
            X_list.append(feats)
            y_list.append(LABEL_TO_IDX[row["label"]])
            groups.append(row["event_id"])
    return (
        np.asarray(X_list, dtype=np.float64),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(groups),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SSA conjunction risk classifier.")
    parser.add_argument("--processed-dir", default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    args = parser.parse_args()

    train_path = os.path.join(args.processed_dir, "train.csv")
    valid_path = os.path.join(args.processed_dir, "valid.csv")
    if not (os.path.exists(train_path) and os.path.exists(valid_path)):
        raise SystemExit("Run prepare_dataset.py first to generate train.csv and valid.csv.")

    X_train, y_train, groups_train = load_csv(train_path)
    X_valid, y_valid, _ = load_csv(valid_path)

    print(f"[train] Train samples: {X_train.shape[0]:,} | features: {X_train.shape[1]}")
    print(f"[train] Valid samples: {X_valid.shape[0]:,}")

    model = HistGradientBoostingClassifier(
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=SEED,
    )

    print("[train] Fitting HistGradientBoostingClassifier ...")
    model.fit(X_train, y_train)

# Quick in-process validation for metadata (authoritative metrics in evaluate_model.py)
    y_prob = model.predict_proba(X_valid)
    y_pred = model.predict(X_valid)
    acc = float(np.mean(y_pred == y_valid))

    # Global feature importance via permutation importance on the validation set.
    # HistGradientBoostingClassifier does NOT expose model.feature_importances_,
    # so we compute a real, model-native importance measure with sklearn's
    # permutation_importance. This is the scientific basis of the ML explainability
    # layer (no fabricated importances, no heavy SHAP dependency).
    print("[train] Computing permutation feature importance on validation set ...")
    perm = permutation_importance(
        model,
        X_valid,
        y_valid,
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
        scoring="accuracy",
    )
    feature_importances = {
        name: float(imp)
        for name, imp in zip(feature_names(), perm.importances_mean)
    }
    importance_basis = "permutation importance on validation set (sklearn.inspection.permutation_importance)"

    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "risk_classifier.joblib")

    payload = {
        "model": model,
        "class_order": CLASS_ORDER,
        "label_to_idx": LABEL_TO_IDX,
        "feature_names": feature_names(),
        "feature_schema": [spec for spec in zip(
            [s[0] for s in __import__("FEATURE_SCHEMA", fromlist=["feature_specs"]).feature_specs()],
            feature_names(),
        )],
        "class_thresholds": class_thresholds,
        "feature_importances": feature_importances,
        "importance_basis": importance_basis,
        "version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(payload, model_path)

    metadata = {
        "model_name": MODEL_NAME,
        "algorithm": "HistGradientBoostingClassifier (scikit-learn)",
        "version": MODEL_VERSION,
        "trained_at": payload["trained_at"],
        "dataset": "ESA Collision Avoidance Challenge (kelvins.esa.int)",
        "dataset_columns": len(feature_names()),
        "features": feature_names(),
        "target": "3-class risk prioritization (Low/Medium/High) from ESA log10 Pc",
        "class_thresholds": class_thresholds,
        "leakage_columns_excluded": LEAKAGE_COLUMNS,
        "n_train_samples": int(X_train.shape[0]),
        "n_valid_samples": int(X_valid.shape[0]),
        "n_train_events": int(len(set(groups_train.tolist()))),
        "hyperparameters": {
            "max_iter": args.max_iter,
            "learning_rate": args.learning_rate,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "class_weight": "balanced",
            "random_state": SEED,
        },
        "validation_accuracy_quick": round(acc, 4),
        "evaluation": "see model_metrics.json (from evaluate_model.py)",
    }
    with open(os.path.join(args.model_dir, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[train] Saved model -> {model_path}")
    print(f"[train] Saved metadata -> {os.path.join(args.model_dir, 'model_metadata.json')}")
    print(f"[train] Quick validation accuracy: {acc:.4f}")
    print("[train] Done. Run evaluate_model.py to compute full metrics.")


if __name__ == "__main__":
    main()
