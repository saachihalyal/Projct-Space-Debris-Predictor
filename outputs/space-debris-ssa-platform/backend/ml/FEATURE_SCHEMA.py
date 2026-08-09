"""
Shared feature schema for the SSA conjunction-risk ML layer.

CRITICAL: This single schema is the source of truth used by BOTH:
  - the training pipeline (backend/ml/prepare_dataset.py, train_model.py)
  - the production inference pipeline (backend/app/services/ai/feature_engineering.py)

Keeping one schema guarantees no training/inference feature mismatch.

Each entry:
  esa_column : exact column name in the ESA Collision Avoidance training CSV
  prod_name  : production feature name computed during conjunction inference
  unit       : physical unit of the feature
  source     : where the value is obtained in production
"""

# Pc thresholds for the 3-class risk-prioritization target.
# These are scientifically derived from the ESA `risk` = log10(Pc) target,
# mapped to the project's existing physics Pc thresholds.
#   High   : Pc >= 1e-4  (High + Critical: operator action required)
#   Medium : 1e-6 <= Pc < 1e-4
#   Low    : Pc < 1e-6    (Safe + Low: routine monitoring)
class_thresholds = {
    "High": 1e-4,
    "Medium": 1e-6,
}

CLASS_ORDER = ["Low", "Medium", "High"]

# Ordered list of (esa_column, prod_name, unit, source)
FEATURE_SCHEMA = [
    ("miss_distance", "miss_distance_m", "meters", "conjunction event miss_distance_m"),
    ("relative_speed", "relative_velocity_km_s", "km/s", "conjunction event relative_velocity_km_s"),
    ("t_sigma_r", "sigma_radial_m", "meters", "conjunction covariance.radial_m"),
    ("t_sigma_t", "sigma_intrack_m", "meters", "conjunction covariance.intrack_m"),
    ("t_sigma_n", "sigma_crosstrack_m", "meters", "conjunction covariance.crosstrack_m"),
    ("t_j2k_sma", "semi_major_axis_km", "km", "derived from primary altitude_km + EARTH_RADIUS_KM"),
    ("t_j2k_inc", "inclination_deg", "degrees", "primary object inclination_deg"),
    ("time_to_tca", "time_to_tca_hours", "hours", "conjunction event tca - now"),
]

# ESA columns that are identifiers or target-related and MUST be excluded as features.
LEAKAGE_COLUMNS = [
    "event_id",
    "mission_id",
    "risk",
    "max_risk_estimate",
    "max_risk_scaling",
]


def feature_names() -> list[str]:
    """Return ordered production feature names."""
    return [prod for _, prod, _, _ in FEATURE_SCHEMA]


def esa_columns() -> list[str]:
    """Return ordered ESA training column names."""
    return [esa for esa, _, _, _ in FEATURE_SCHEMA]


def feature_specs() -> list[tuple]:
    """Return the full schema tuples."""
    return list(FEATURE_SCHEMA)
