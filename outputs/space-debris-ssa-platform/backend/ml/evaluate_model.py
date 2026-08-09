"""
Evaluate the trained SSA conjunction-risk classifier.

Loads the trained model (risk_classifier.joblib) and the event-grouped
validation set (valid.csv), then computes and writes authoritative metrics:

  backend/models/model_metrics.json

Metrics include accuracy, balanced accuracy, per-class precision/recall/F1,
macro/micro averages, confusion matrix, and -- critically -- High + Medium
recall (the classes that matter most for SSA decision support).

No metrics are fabricated; all values come from actual model evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from FEATURE_SCHEMA import CLASS_ORDER, esa_columns

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # backend/
DEFAULT_PROCESSED_DIR = os.path.join(HERE, "processed")
DEFAULT_MODEL_DIR = os.path.join(ROOT, "models")


def load_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    feature_cols = esa_columns()
    X_list = []
    y_list = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            feats = []
            for col in feature_cols:
                try:
                    feats.append(float(row.get(col)))
                except (ValueError, TypeError):
                    feats.append(math.nan)
            X_list.append(feats)
            y_list.append(row["label"])
    return np.asarray(X_list, dtype=np.float64), np.asarray(y_list)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SSA conjunction-risk classifier.")
    parser.add_argument("--processed-dir", default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    model_path = os.path.join(args.model_dir, "risk_classifier.joblib")
    if not os.path.exists(model_path):
        raise SystemExit("Model not found. Run train_model.py first.")

    valid_path = os.path.join(args.processed_dir, "valid.csv")
    if not os.path.exists(valid_path):
        raise SystemExit("valid.csv not found. Run prepare_dataset.py first.")

    payload = joblib.load(model_path)
    model = payload["model"]
    class_order = payload["class_order"]  # ["Low","Medium","High"]
    label_to_idx = payload["label_to_idx"]

    X_valid, y_true = load_csv(valid_path)
    y_true_idx = np.array([label_to_idx[label] for label in y_true])

    y_prob = model.predict_proba(X_valid)
    y_pred_idx = np.argmax(y_prob, axis=1)
    y_pred = np.array([class_order[i] for i in y_pred_idx])

    # Map to class names
    true_names = np.array([class_order[i] for i in y_true_idx])
    pred_names = np.array([class_order[i] for i in y_pred_idx])

    accuracy = accuracy_score(true_names, pred_names)
    balanced_acc = balanced_accuracy_score(true_names, pred_names)
    precision = precision_score(true_names, pred_names, average="macro", zero_division=0)
    recall = recall_score(true_names, pred_names, average="macro", zero_division=0)
    f1 = f1_score(true_names, pred_names, average="macro", zero_division=0)
    cm = confusion_matrix(true_names, pred_names, labels=class_order)

    # Per-class metrics
    per_class = {}
    for label in class_order:
        idx_true = true_names == label
        idx_pred = pred_names == label
        tp = int(np.sum(idx_true & idx_pred))
        fp = int(np.sum(~idx_true & idx_pred))
        fn = int(np.sum(idx_true & ~idx_pred))
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        per_class[label] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f, 4),
            "support": int(np.sum(idx_true)),
        }

    # High + Medium recall (the classes requiring attention)
    attention_true = np.isin(true_names, ["High", "Medium"])
    attention_recall = recall_score(true_names, pred_names, pos_label=None, average=None, zero_division=0)
    high_recall = per_class["High"]["recall"]
    medium_recall = per_class["Medium"]["recall"]

    metrics = {
        "model": payload.get("version", "unknown"),
        "n_valid_samples": int(len(y_true)),
        "accuracy": round(accuracy, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "precision_macro": round(precision, 4),
        "recall_macro": round(recall, 4),
        "f1_macro": round(f1, 4),
        "per_class": per_class,
        "high_recall": round(high_recall, 4),
        "medium_recall": round(medium_recall, 4),
        "confusion_matrix": {
            "labels": class_order,
            "matrix": cm.tolist(),
        },
        "classification_report": classification_report(
            true_names, pred_names, labels=class_order, zero_division=0, output_dict=True
        ),
    }

    os.makedirs(args.model_dir, exist_ok=True)
    out_path = os.path.join(args.model_dir, "model_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 60)
    print("MODEL EVALUATION (validation set, event-grouped)")
    print("=" * 60)
    print(f"Samples: {len(y_true):,}")
    print(f"Accuracy          : {accuracy:.4f}")
    print(f"Balanced accuracy : {balanced_acc:.4f}")
    print(f"Precision (macro) : {precision:.4f}")
    print(f"Recall (macro)    : {recall:.4f}")
    print(f"F1 (macro)        : {f1:.4f}")
    print("\nPer-class:")
    for label in class_order:
        pc = per_class[label]
        print(
            f"  {label:<8} P={pc['precision']:.4f} R={pc['recall']:.4f} "
            f"F1={pc['f1']:.4f} support={pc['support']}"
        )
    print(f"\n*** High recall   : {high_recall:.4f}  (critical for SSA) ***")
    print(f"*** Medium recall : {medium_recall:.4f} ***")
    print("\nConfusion matrix:")
    print("      " + "  ".join(f"{c:>7}" for c in class_order))
    for i, c in enumerate(class_order):
        print(f"  {c:<6}" + "".join(f"{v:>7}" for v in cm[i]))
    print(f"\nMetrics written -> {out_path}")


if __name__ == "__main__":
    main()
