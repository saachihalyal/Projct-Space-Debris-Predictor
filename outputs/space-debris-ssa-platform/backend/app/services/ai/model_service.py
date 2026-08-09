"""
Production ML model service for the SSA platform.

Loads the trained conjunction-risk classifier once (lazy, on first use) and
performs inference on conjunction events. If the model file is missing or
unloadable, the service returns a clear DEGRADED state and does NOT pretend
that ML inference is running. The physics-based layer remains the scientific
foundation in that case.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.services.ai.feature_engineering import (
    FEATURE_NAMES,
    feature_vector,
    is_feature_row_valid,
)

logger = logging.getLogger(__name__)

# Path resolution: backend/models/risk_classifier.joblib
BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
DEFAULT_MODEL_DIR = os.path.join(BACKEND_DIR, "models")
MODEL_PATH = os.path.join(DEFAULT_MODEL_DIR, "risk_classifier.joblib")
METADATA_PATH = os.path.join(DEFAULT_MODEL_DIR, "model_metadata.json")
METRICS_PATH = os.path.join(DEFAULT_MODEL_DIR, "model_metrics.json")

# Production risk classes (order matches training target encoding).
CLASS_ORDER = ["Low", "Medium", "High"]

# Map the model's 3-class output to the project's 5-level display classes.
#   Low  -> Safe/Low
#   Medium -> Medium
#   High -> High/Critical
CLASS_TO_RISK_LEVEL = {
    "Low": "Low",
    "Medium": "Medium",
    "High": "High",
}


@dataclass
class MLResult:
    """Result of ML inference on a single conjunction event."""

    available: bool
    ml_risk_class: str | None = None
    ml_probability: float | None = None
    ml_confidence: float | None = None
    class_probabilities: dict[str, float] = field(default_factory=dict)
    top_features: list[dict[str, Any]] = field(default_factory=list)
    model_info: dict[str, Any] = field(default_factory=dict)
    degraded_reason: str | None = None
    physics_risk: str | None = None
    physics_pc: float | None = None


class RiskModelService:
    """Lazy-loaded wrapper around the serialized conjunction-risk classifier."""

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        metadata_path: str = METADATA_PATH,
        metrics_path: str = METRICS_PATH,
    ) -> None:
        self._model_path = model_path
        self._metadata_path = metadata_path
        self._metrics_path = metrics_path
        self._payload: Any = None
        self._loaded = False
        self._load_error: str | None = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        if not os.path.exists(self._model_path):
            self._load_error = (
                f"Model file not found at {self._model_path}. "
                "Run the offline training pipeline (backend/ml/train_model.py) once."
            )
            logger.warning("ML model unavailable: %s", self._load_error)
            return

        try:
            import joblib  # imported lazily to keep API startup light

            self._payload = joblib.load(self._model_path)
            self._loaded = True
            self._load_error = None
            logger.info("ML model loaded from %s", self._model_path)
        except Exception as exc:  # pragma: no cover - defensive
            self._load_error = f"Failed to load model: {exc}"
            logger.exception("ML model load failed")

    @property
    def available(self) -> bool:
        self._ensure_loaded()
        return self._loaded

    @property
    def load_error(self) -> str | None:
        self._ensure_loaded()
        return self._load_error

    def model_info(self) -> dict[str, Any]:
        """Return model metadata + metrics for display/versioning."""
        info: dict[str, Any] = {
            "available": self.available,
            "model_name": "SSA Conjunction Risk Classifier",
            "algorithm": "HistGradientBoostingClassifier",
            "features": FEATURE_NAMES,
        }
        if self.available:
            payload = self._payload
            info["version"] = payload.get("version", "unknown")
            info["class_order"] = payload.get("class_order", CLASS_ORDER)
            info["class_thresholds"] = payload.get("class_thresholds", {})
            info["trained_at"] = payload.get("trained_at")
            if os.path.exists(self._metadata_path):
                try:
                    with open(self._metadata_path) as f:
                        info["metadata"] = json.load(f)
                except Exception:
                    pass
            if os.path.exists(self._metrics_path):
                try:
                    with open(self._metrics_path) as f:
                        metrics = json.load(f)
                    info["metrics"] = {
                        "accuracy": metrics.get("accuracy"),
                        "balanced_accuracy": metrics.get("balanced_accuracy"),
                        "f1_macro": metrics.get("f1_macro"),
                        "high_recall": metrics.get("high_recall"),
                        "medium_recall": metrics.get("medium_recall"),
                        "n_valid_samples": metrics.get("n_valid_samples"),
                    }
                except Exception:
                    pass
        else:
            info["load_error"] = self._load_error
        return info

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, event: dict[str, Any]) -> MLResult:
        """Run ML inference on a single conjunction event."""
        self._ensure_loaded()

        physics_risk = event.get("physics_risk") or event.get("risk_level")
        physics_pc = event.get("probability_of_collision") or event.get("pc")

        if not self._loaded or self._payload is None:
            return MLResult(
                available=False,
                physics_risk=physics_risk,
                physics_pc=physics_pc,
                degraded_reason=self._load_error or "Model not loaded.",
            )

        vector = feature_vector(event)
        if not is_feature_row_valid(vector):
            return MLResult(
                available=False,
                physics_risk=physics_risk,
                physics_pc=physics_pc,
                degraded_reason="Conjunction features contained missing values; ML skipped.",
            )

        try:
            model = self._payload["model"]
            class_order = self._payload["class_order"]
            cls_idx = int(np.argmax(model.predict_proba([np.asarray(vector, dtype=np.float64)])[0]))
            probs = model.predict_proba([np.asarray(vector, dtype=np.float64)])[0]
        except Exception as exc:  # pragma: no cover - defensive
            return MLResult(
                available=False,
                physics_risk=physics_risk,
                physics_pc=physics_pc,
                degraded_reason=f"Inference failed: {exc}",
            )

        class_probs = {c: round(float(p), 4) for c, p in zip(class_order, probs)}
        best_class = class_order[cls_idx]
        best_prob = float(probs[cls_idx])

        # Confidence is the probability of the predicted class.
        confidence = best_prob * 100.0

        top_features = self._importance_for_vector(vector, best_class)

        return MLResult(
            available=True,
            ml_risk_class=best_class,
            ml_probability=round(best_prob, 4),
            ml_confidence=round(confidence, 1),
            class_probabilities=class_probs,
            top_features=top_features,
            model_info=self.model_info(),
            physics_risk=physics_risk,
            physics_pc=physics_pc,
        )

    def predict_many(self, events: list[dict[str, Any]]) -> list[MLResult]:
        """Run ML inference on a list of conjunction events."""
        return [self.predict(event) for event in events]

# ------------------------------------------------------------------
    # Explainability (global feature importance from the trained model)
    # ------------------------------------------------------------------
    def _importance_for_vector(self, vector: list[float], predicted_class: str) -> list[dict[str, Any]]:
        """Return top contributing features using the stored permutation importance.

        HistGradientBoostingClassifier does NOT expose model.feature_importances_,
        so during training we computed and stored permutation importance on the
        validation set (sklearn.inspection.permutation_importance). We read those
        stable, real importances here as the explainability signal. This is a
        lightweight, dependency-free, scientifically defensible approach (no SHAP).
        """
        payload = self._payload
        importances = payload.get("feature_importances")
        if not importances:
            return []

        names = payload.get("feature_names", FEATURE_NAMES)
        if len(names) != len(FEATURE_NAMES):
            names = FEATURE_NAMES

        ranked = sorted(
            zip(names, [max(0.0, importances.get(n, 0.0)) for n in names]),
            key=lambda item: item[1],
            reverse=True,
        )
        total = sum(item[1] for item in ranked) or 1.0
        top = []
        for name, imp in ranked[:5]:
            if imp <= 0.0:
                continue
            top.append(
                {
                    "feature": name,
                    "contribution_pct": round(float(imp) / total * 100.0, 1),
                    "value": float(dict(zip(FEATURE_NAMES, vector)).get(name, float("nan"))),
                }
            )
        # If all importances were non-positive, fall back to the full ranked list.
        if not top:
            for name, imp in ranked[:5]:
                top.append(
                    {
                        "feature": name,
                        "contribution_pct": round(float(imp) / total * 100.0, 1),
                        "value": float(dict(zip(FEATURE_NAMES, vector)).get(name, float("nan"))),
                    }
                )
        return top


# Singleton instance
model_service = RiskModelService()
