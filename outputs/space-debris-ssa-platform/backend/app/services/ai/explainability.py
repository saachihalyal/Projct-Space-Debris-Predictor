"""
Explainable AI layer for the SSA platform.

Distinguishes PHYSICS evidence (collision probability, miss distance, relative
velocity, covariance) from ML evidence (the trained classifier's predicted risk
class, confidence, and top contributing features). The user is never misled into
thinking a heuristic explanation is an ML explanation.
"""
from __future__ import annotations

import math
from typing import Any

PHYSICS_LEVEL_LABEL = {
    "Safe": "Safe",
    "Low": "Low",
    "Medium": "Medium",
    "High": "High",
    "Critical": "Critical",
}


def build_physics_evidence(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a list of physics-evidence items from the conjunction event."""
    pc = float(event.get("probability_of_collision") or event.get("pc") or 0.0)
    miss_m = float(event.get("miss_distance_m") or 0.0)
    rel_v = float(event.get("relative_velocity_km_s") or 0.0)
    cov = event.get("covariance") or {}

    evidence = [
        {
            "label": "Collision probability (Foster 2D)",
            "value": f"{pc:.3e}",
            "signal": _pc_signal(pc),
        },
        {
            "label": "Miss distance",
            "value": f"{miss_m:,.1f} m",
            "signal": _miss_signal(miss_m),
        },
        {
            "label": "Relative velocity",
            "value": f"{rel_v:.3f} km/s",
            "signal": "neutral",
        },
        {
            "label": "Combined covariance",
            "value": f"{float(cov.get('norm_m') or 0):,.0f} m",
            "signal": _cov_signal(float(cov.get("norm_m") or 0)),
        },
    ]
    return evidence


def build_ml_evidence(ml_result: Any) -> list[dict[str, Any]]:
    """Build a list of ML-evidence items from the MLResult."""
    if ml_result is None or not ml_result.available:
        return [
            {
                "label": "ML model status",
                "value": "Unavailable",
                "signal": "unavailable",
            }
        ]

    items = [
        {
            "label": "Predicted risk class (ML)",
            "value": ml_result.ml_risk_class,
            "signal": "high" if ml_result.ml_risk_class == "High" else "medium" if ml_result.ml_risk_class == "Medium" else "low",
        },
        {
            "label": "Model confidence",
            "value": f"{ml_result.ml_confidence}%",
            "signal": "high" if (ml_result.ml_confidence or 0) >= 70 else "medium",
        },
    ]
    for feature in ml_result.top_features[:3]:
        items.append(
            {
                "label": f"Top feature: {feature['feature'].replace('_', ' ')}",
                "value": f"{feature['contribution_pct']}%",
                "signal": "neutral",
            }
        )
    return items


def build_explanation(event: dict[str, Any], ml_result: Any) -> str:
    """Compose a human-readable explanation that separates physics and ML evidence."""
    physics_risk = event.get("physics_risk") or event.get("risk_level") or "Low"
    parts = [f"Physics assessment: {physics_risk} risk by Foster 2D probability."]

    if ml_result is not None and ml_result.available:
        parts.append(
            f"ML assessment: the trained classifier predicts {ml_result.ml_risk_class} "
            f"risk with {ml_result.ml_confidence}% confidence "
            f"(probabilities: {', '.join(f'{k}={v}' for k, v in ml_result.class_probabilities.items())})."
        )
        if ml_result.top_features:
            top = ml_result.top_features[0]
            parts.append(
                f"Top ML driver: {top['feature'].replace('_', ' ')} "
                f"(gain contribution {top['contribution_pct']}%)."
            )
    else:
        reason = getattr(ml_result, "degraded_reason", None) or "ML model unavailable."
        parts.append(f"ML assessment unavailable ({reason}). Physics-based assessment retained.")

    return " ".join(parts)


def build_recommended_action(event: dict[str, Any], ml_result: Any) -> str:
    """Combine physics and ML risk to produce a final decision-support action."""
    physics_risk = event.get("physics_risk") or event.get("risk_level") or "Low"

    # Effective risk is the max of physics and ML class.
    effective = physics_risk
    if ml_result is not None and ml_result.available and ml_result.ml_risk_class == "High":
        effective = "High" if physics_risk in ("Low", "Medium") else physics_risk

    return {
        "Critical": "Immediate operator review and maneuver preparation required.",
        "High": "Schedule conjunction review and prepare avoidance maneuver options.",
        "Medium": "Add to analyst watchlist and refresh covariance before TCA.",
        "Low": "Continue automated monitoring.",
        "Safe": "No operator action required.",
    }.get(effective, "Continue automated monitoring.")


def _pc_signal(pc: float) -> str:
    if pc >= 1e-4:
        return "high"
    if pc >= 1e-6:
        return "medium"
    return "low"


def _miss_signal(miss_m: float) -> str:
    if miss_m < 500:
        return "high"
    if miss_m < 2000:
        return "medium"
    return "low"


def _cov_signal(norm_m: float) -> str:
    if norm_m > 2000:
        return "high"
    if norm_m > 1000:
        return "medium"
    return "low"
