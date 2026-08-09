"""
Feature engineering for the production SSA conjunction-risk ML layer.

This module converts a live conjunction event (dict, as produced by
backend/app/services/conjunction.py) into the exact ordered feature vector
expected by the trained model. The feature order and semantics MUST match
the single source of truth defined in backend/ml/FEATURE_SCHEMA.py.

Because both training and inference use the same schema, there is no
training/inference feature mismatch.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

# Keep Earth radius in sync with backend/app/services/orbit.py
EARTH_RADIUS_KM = 6378.137

# Ordered production feature names (matches backend/ml/FEATURE_SCHEMA.feature_names())
FEATURE_NAMES = [
    "miss_distance_m",
    "relative_velocity_km_s",
    "sigma_radial_m",
    "sigma_intrack_m",
    "sigma_crosstrack_m",
    "semi_major_axis_km",
    "inclination_deg",
    "time_to_tca_hours",
]


def _to_float(value: Any, default: float = math.nan) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (ValueError, TypeError):
        return default


def _parse_tca(tca: Any) -> datetime | None:
    if not tca:
        return None
    try:
        text = str(tca).replace("Z", "+00:00")
        return datetime.fromisoformat(text)
    except (ValueError, TypeError):
        return None


def extract_features(event: dict[str, Any], now: datetime | None = None) -> dict[str, float]:
    """
    Extract the ordered production feature vector from a conjunction event.

    Returns a dict keyed by FEATURE_NAMES. NaN values are preserved so the
    calling layer can decide how to handle missing/invalid features.
    """
    now = now or datetime.now(timezone.utc)

    covariance = event.get("covariance") or {}
    primary = event.get("primary") or event.get("obj_a") or {}

    # Semi-major axis approximated from primary altitude (km) + Earth radius.
    altitude_km = _to_float(primary.get("altitude_km"))
    semi_major_axis_km = altitude_km + EARTH_RADIUS_KM if math.isfinite(altitude_km) else math.nan

    tca = _parse_tca(event.get("tca"))
    if tca is not None:
        time_to_tca_hours = (tca - now).total_seconds() / 3600.0
    else:
        time_to_tca_hours = math.nan

    return {
        "miss_distance_m": _to_float(event.get("miss_distance_m")),
        "relative_velocity_km_s": _to_float(event.get("relative_velocity_km_s")),
        "sigma_radial_m": _to_float(covariance.get("radial_m")),
        "sigma_intrack_m": _to_float(covariance.get("intrack_m")),
        "sigma_crosstrack_m": _to_float(covariance.get("crosstrack_m")),
        "semi_major_axis_km": semi_major_axis_km,
        "inclination_deg": _to_float(primary.get("inclination_deg")),
        "time_to_tca_hours": time_to_tca_hours,
    }


def feature_vector(event: dict[str, Any], now: datetime | None = None) -> list[float]:
    """Return the ordered numeric feature vector (list) for model.predict."""
    features = extract_features(event, now=now)
    return [features[name] for name in FEATURE_NAMES]


def is_feature_row_valid(vector: list[float]) -> bool:
    """Return True if no feature is NaN (i.e. the row is usable for inference)."""
    return all(math.isfinite(v) for v in vector)


def describe_features(event: dict[str, Any], now: datetime | None = None) -> list[dict[str, Any]]:
    """Return a human-readable feature description for the explainability layer."""
    features = extract_features(event, now=now)
    return [
        {
            "name": name,
            "value": features[name],
            "unit": _unit(name),
        }
        for name in FEATURE_NAMES
    ]


def _unit(name: str) -> str:
    return {
        "miss_distance_m": "m",
        "relative_velocity_km_s": "km/s",
        "sigma_radial_m": "m",
        "sigma_intrack_m": "m",
        "sigma_crosstrack_m": "m",
        "semi_major_axis_km": "km",
        "inclination_deg": "deg",
        "time_to_tca_hours": "h",
    }.get(name, "")
