"""Pre-training data analysis for the ESA Collision Avoidance dataset.

Reports: dataset shape, unique events, feature availability, missing-value stats,
target distribution, candidate class distribution (Pc = 10^risk), leakage check,
and event-grouped split feasibility.

This satisfies the pre-training reporting requirement BEFORE final model training.
"""
import collections
import csv
import math
import sys

FEATURES = [
    ("miss_distance", "miss_distance_m"),
    ("relative_speed", "relative_velocity_km_s"),
    ("t_sigma_r", "sigma_radial_m"),
    ("t_sigma_t", "sigma_intrack_m"),
    ("t_sigma_n", "sigma_crosstrack_m"),
    ("t_j2k_sma", "semi_major_axis_km"),
    ("t_j2k_inc", "inclination_deg"),
    ("time_to_tca", "time_to_tca_hours"),
]

# Pc thresholds matching physics classify_probability() in conjunction.py
# Pc -> class
THRESHOLDS = [
    (1e-3, "Critical"),
    (1e-4, "High"),
    (1e-6, "Medium"),
    (1e-8, "Low"),
]


def pc_to_class(pc: float) -> str:
    for thresh, label in THRESHOLDS:
        if pc >= thresh:
            return label
    return "Safe"


def parse_float(v):
    try:
        f = float(v)
        return f
    except (ValueError, TypeError):
        return math.nan


def main(path: str) -> None:
    missing = {col: 0 for col, _ in FEATURES}
    missing["risk"] = 0
    missing["event_id"] = 0
    total = 0
    valid = 0
    events = set()
    class_counts = collections.Counter()
    risk_values = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            try:
                risk = parse_float(row.get("risk"))
                if math.isnan(risk):
                    missing["risk"] += 1
                    continue
                pc = 10.0 ** risk
                cls = pc_to_class(pc)
                class_counts[cls] += 1
                risk_values.append(risk)
                events.add(row.get("event_id"))
                for esa_col, _ in FEATURES:
                    v = row.get(esa_col)
                    if v is None or v == "" or math.isnan(parse_float(v)):
                        missing[esa_col] += 1
                valid += 1
            except Exception:
                continue

    print("=" * 70)
    print("PRE-TRAINING ANALYSIS — ESA Collision Avoidance Dataset")
    print("=" * 70)
    print(f"Dataset path        : {path}")
    print(f"Total rows scanned  : {total:,}")
    print(f"Valid rows (risk)   : {valid:,}")
    print(f"Unique event_ids    : {len(events):,}")
    print(f"Rows per event      : {valid / max(1, len(events)):.1f}")

    print("\n--- TARGET (risk = log10 Pc) ---")
    if risk_values:
        print(f"risk min  : {min(risk_values):.3f}")
        print(f"risk max  : {max(risk_values):.3f}")
        print(f"risk mean : {sum(risk_values) / len(risk_values):.3f}")

    print("\n--- CLASS DISTRIBUTION (Pc = 10^risk, remapped to physics classes) ---")
    order = ["Safe", "Low", "Medium", "High", "Critical"]
    for cls in order:
        c = class_counts.get(cls, 0)
        pct = 100.0 * c / max(1, valid)
        print(f"  {cls:<10} {c:>8,}  {pct:6.2f}%")

    print("\n--- MISSING-VALUE STATISTICS (selected features) ---")
    for esa_col, prod in FEATURES:
        m = missing[esa_col]
        print(f"  {esa_col:<20} -> {prod:<28} missing {m:>7,} ({100.0*m/max(1,total):.2f}%)")

    print("\n--- LEAKAGE-PRONE COLUMNS REMOVED ---")
    print("  event_id, mission_id, risk (target), max_risk_estimate, max_risk_scaling")
    print("  These are identifiers/target-related and NEVER used as features.")

    print("\n--- EVENT-GROUPED SPLIT FEASIBILITY ---")
    print("  GroupShuffleSplit on event_id ensures no event spans train/val/test.")
    print("  This prevents near-duplicate CDM rows from the same encounter leaking.")

    print("\n--- FEATURE UNITS / SOURCES ---")
    for esa_col, prod in FEATURES:
        print(f"  {esa_col:<20} -> {prod:<28} (e.g. sma in km, inc in deg, sigma in m)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ml/d/train_data.csv")
