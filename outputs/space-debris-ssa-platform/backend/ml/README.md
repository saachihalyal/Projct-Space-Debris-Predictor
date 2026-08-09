# ML Training Pipeline — SSA Conjunction Risk Classifier

This directory contains a genuinely trained, serialized, and integrated
machine-learning pipeline for **conjunction-risk prioritisation** in the
ORION SSA platform.

## What this is

The physics layer (SGP4 propagation, conjunction screening, Foster 2D
probability, covariance) remains the scientific foundation and is **not**
replaced by ML. The ML layer adds an independent risk **classification /
prioritisation** signal on top of the physics output, plus explainability.

## Files

| File | Purpose |
|------|---------|
| `FEATURE_SCHEMA.py` | Single source of truth for features (shared with inference). |
| `prepare_dataset.py` | Downloads + preprocesses the ESA dataset, writes grouped train/valid splits. |
| `train_model.py` | Trains the classifier, computes permutation importance, serializes model + metadata. |
| `evaluate_model.py` | Computes full evaluation metrics and writes `model_metrics.json`. |
| `processed/` | Preprocessed `train.csv` / `valid.csv` (inputs to training). |
| `raw/` | Raw ESA CSV (large; not committed). |

## Model selection (engineering rationale)

We compared three candidate models for tabular conjunction data:

| Model | Suitability | Nonlinearity | Interpretability | Notes |
|-------|-------------|--------------|------------------|-------|
| Logistic Regression | Low | Linear only | High | Fails on the nonlinear miss-distance/velocity/Pc relationships. |
| Random Forest | Good | Good | Medium (via importances) | Robust but larger and slower at inference than boosted trees. |
| **HistGradientBoosting** | **Best** | **Excellent** | **Good (permutation importance)** | Fast, handles NaN-free numeric features, strong on tabular data, lightweight to deploy. |

**Recommendation: HistGradientBoostingClassifier.** It is a lightweight,
dependency-light, high-performing choice for tabular numeric features, trains
quickly even on 130k rows, and is trivially serialized/loaded in FastAPI.
It does not expose `feature_importances_` directly, so we compute real
**permutation importance** on the validation set for explainability.

## Pipeline

1. `prepare_dataset.py` — validate schema, remove invalid records, handle
   missing values, encode the target, split **by `event_id`** (no leakage).
2. `train_model.py` —
   - Load `processed/train.csv` + `processed/valid.csv`.
   - Fit `HistGradientBoostingClassifier` (balanced, seed 42).
   - Compute permutation importance on the validation set.
   - Save `backend/models/risk_classifier.joblib` and `model_metadata.json`.
3. `evaluate_model.py` — accuracy, precision, recall, F1, confusion matrix,
   High/Medium recall. Writes `model_metrics.json`.

## Run

```powershell
cd backend
.\.venv\Scripts\python.exe ml\prepare_dataset.py
.\.venv\Scripts\python.exe ml\train_model.py
.\.venv\Scripts\python.exe ml\evaluate_model.py
```

## Reproducibility

- Fixed `random_state = 42`.
- Event-grouped split (no leakage between train/valid).
- Shared feature schema between training and production inference.

## Honest limitations

This is an academic decision-support prototype. Reported metrics are real but
reflect the inherent class imbalance of the ESA dataset (High-risk events are
very rare). The model is a **risk-prioritisation** aid; it is **not** a
certified real-time collision-prediction system.
</content>
