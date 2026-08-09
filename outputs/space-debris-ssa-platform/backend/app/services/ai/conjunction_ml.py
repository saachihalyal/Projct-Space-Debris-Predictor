"""
ML integration orchestration for conjunction events.

This module is the bridge between the existing physics-based conjunction
pipeline (conjunction.py) and the trained ML model. It enriches each conjunction
event with an ML risk classification, confidence, class probabilities, top
features, and a combined physics+ML explanation — while leaving the physics
values (Foster Pc, miss distance, covariance) untouched.
"""
from __future__ import annotations

from typing import Any

from app.services.ai.explainability import (
    build_explanation,
    build_ml_evidence,
    build_physics_evidence,
    build_recommended_action,
)
from app.services.ai.model_service import MLResult, model_service


def enrich_conjunction(event: dict[str, Any]) -> dict[str, Any]:
    """
    Enrich a single conjunction event with ML inference results.

    The event dict is copied and extended; the original physics fields are
    preserved verbatim. If the ML model is unavailable, the event still carries
    a clear `ml_status` marker so the UI can flag a degraded state.
    """
    result: MLResult = model_service.predict(event)
    enriched = dict(event)

    enriched["ml_status"] = "available" if result.available else "degraded"
    enriched["ml_risk_class"] = result.ml_risk_class
    enriched["ml_probability"] = result.ml_probability
    enriched["ml_confidence"] = result.ml_confidence
    enriched["ml_class_probabilities"] = result.class_probabilities
    enriched["ml_top_features"] = result.top_features
    enriched["ml_degraded_reason"] = result.degraded_reason
    enriched["ml_model_info"] = result.model_info

    # Physics + ML explainability
    enriched["physics_evidence"] = build_physics_evidence(event)
    enriched["ml_evidence"] = build_ml_evidence(result)
    enriched["ai_explanation"] = build_explanation(event, result)
    enriched["suggested_action"] = build_recommended_action(event, result)

    return enriched


def enrich_conjunctions(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enrich a list of conjunction events with ML inference."""
    return [enrich_conjunction(event) for event in events]


def ml_status_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Summarize the ML layer status across a set of enriched events, for the
    Smart Filter / dashboard.
    """
    available = [e for e in events if e.get("ml_status") == "available"]
    degraded = [e for e in events if e.get("ml_status") == "degraded"]

    high_ml = sum(1 for e in available if e.get("ml_risk_class") == "High")
    medium_ml = sum(1 for e in available if e.get("ml_risk_class") == "Medium")
    confidences = [e.get("ml_confidence") for e in available if e.get("ml_confidence") is not None]
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    return {
        "model_available": bool(available),
        "events_processed": len(events),
        "available_count": len(available),
        "degraded_count": len(degraded),
        "degraded_reason": degraded[0].get("ml_degraded_reason") if degraded else None,
        "high_risk_ml": high_ml,
        "medium_risk_ml": medium_ml,
        "avg_confidence_pct": round(avg_conf, 1),
        "model_info": available[0].get("ml_model_info") if available else {"available": False},
    }


def model_health() -> dict[str, Any]:
    """Return the ML model's availability + version info for /api/health."""
    return model_service.model_info()
