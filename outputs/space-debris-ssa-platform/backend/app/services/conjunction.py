from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from app.models import RiskCell, SpaceObject
from app.services.ai.conjunction_ml import enrich_conjunction, enrich_conjunctions, ml_status_summary


RISK_PRIORITY = {
    "Safe": 8,
    "Low": 26,
    "Medium": 54,
    "High": 82,
    "Critical": 96,
}

AI_CLASS_BY_RISK = {
    "Safe": "IGNORE",
    "Low": "MONITOR",
    "Medium": "WATCHLIST",
    "High": "HIGH",
    "Critical": "HIGH",
}


def foster_2d_probability(
    miss_distance_m: float,
    relative_velocity_m_s: float,
    hard_body_radius_m: float = 10.0,
    sigma_radial_m: float = 50.0,
    sigma_intrack_m: float = 250.0,
    sigma_crosstrack_m: float = 100.0,
) -> float:
    """Approximate Foster 2D probability by integrating a Gaussian encounter plane."""
    sigma_x = max(1.0, math.sqrt(sigma_radial_m**2 + sigma_crosstrack_m**2))
    sigma_y = max(1.0, math.sqrt(sigma_intrack_m**2 + sigma_crosstrack_m**2))
    radius = max(0.1, hard_body_radius_m)
    samples = 44
    total = 0.0
    velocity_scale = 1.0 + min(0.18, max(0.0, relative_velocity_m_s - 1_000.0) / 100_000.0)

    for i in range(samples):
        x = -radius + (2 * radius * (i + 0.5) / samples)
        for j in range(samples):
            y = -radius + (2 * radius * (j + 0.5) / samples)
            if x * x + y * y > radius * radius:
                continue
            dx = (x - miss_distance_m) / sigma_x
            dy = y / sigma_y
            total += math.exp(-0.5 * (dx * dx + dy * dy)) / (2 * math.pi * sigma_x * sigma_y)

    area = (2 * radius / samples) ** 2
    return max(0.0, min(1.0, total * area * velocity_scale))


def classify_probability(pc: float) -> str:
    if pc >= 1e-3:
        return "Critical"
    if pc >= 1e-4:
        return "High"
    if pc >= 1e-6:
        return "Medium"
    if pc >= 1e-8:
        return "Low"
    return "Safe"


def confidence_from_features(pc: float, covariance_norm_m: float, miss_distance_m: float) -> float:
    covariance_quality = 1.0 - min(0.42, covariance_norm_m / 2_400.0)
    probability_signal = min(0.28, max(0.0, math.log10(max(pc, 1e-12)) + 8) / 20)
    geometry_signal = min(0.2, 700.0 / max(700.0, miss_distance_m) * 0.2)
    return round(max(58.0, min(98.0, (covariance_quality + probability_signal + geometry_signal) * 82)), 1)


def build_conjunctions(
    objects: list[SpaceObject],
    risk_cells: list[RiskCell],
    *,
    limit: int = 80,
    horizon_hours: int = 48,
) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    events: list[dict[str, Any]] = []
    used_pairs: set[tuple[str, str]] = set()
    by_band: dict[str, list[SpaceObject]] = {}
    for obj in objects:
        by_band.setdefault(obj.band, []).append(obj)

    candidate_cells = risk_cells[: max(12, min(40, len(risk_cells)))] or []
    for cell_index, cell in enumerate(candidate_cells):
        members = [
            obj
            for obj in by_band.get(cell.band, [])
            if abs(obj.altitude_km - cell.altitude_km) <= 650
            and abs(obj.inclination_deg - cell.inclination_deg) <= 18
        ]
        if len(members) < 2:
            members = sorted(by_band.get(cell.band, []), key=lambda item: item.future_risk, reverse=True)[:8]
        members = sorted(
            members,
            key=lambda item: (
                abs(item.altitude_km - cell.altitude_km),
                abs(item.inclination_deg - cell.inclination_deg),
                -item.collision_probability,
            ),
        )
        for offset in range(0, max(0, len(members) - 1), 2):
            if len(events) >= limit:
                break
            a = members[offset]
            b = members[offset + 1]
            pair_key = tuple(sorted((a.id, b.id)))
            if pair_key in used_pairs:
                continue
            used_pairs.add(pair_key)
            events.append(_event_from_pair(a, b, cell, len(events), now, horizon_hours, cell_index))

    if len(events) < min(limit, 24):
        ranked = sorted(objects, key=lambda item: (item.band, -item.future_risk, item.altitude_km))
        for index in range(len(ranked) - 1):
            if len(events) >= min(limit, 40):
                break
            a = ranked[index]
            b = ranked[index + 1]
            if a.band != b.band:
                continue
            pair_key = tuple(sorted((a.id, b.id)))
            if pair_key in used_pairs:
                continue
            used_pairs.add(pair_key)
            synthetic_cell = _cell_from_objects(a, b, index)
            events.append(_event_from_pair(a, b, synthetic_cell, len(events), now, horizon_hours, index))

    # Sort by priority, then assign stable CJ IDs.
    events.sort(key=lambda item: (-item["priority_score"], -item["probability_of_collision"]))
    for index, event in enumerate(events):
        event["id"] = f"CJ-{index + 1:04d}"

    # Enrich each physics-derived conjunction with the trained ML classifier.
    # Physics values (Foster Pc, miss distance, covariance) are preserved.
    events = enrich_conjunctions(events[:limit])

    return events[:limit]


def build_smart_filter(events: list[dict[str, Any]], total_objects: int) -> dict[str, Any]:
    by_class: dict[str, int] = {}
    for event in events:
        by_class[event["ai_class"]] = by_class.get(event["ai_class"], 0) + 1

    # Retention now considers BOTH physics risk and the trained ML risk class.
    # An event is retained if physics flags it (WATCHLIST/HIGH) OR the ML model
    # predicts High risk. This means the ML layer can elevate events that pure
    # physics screening might underweight, and it never silently drops physics.
    retained = [
        event
        for event in events
        if event["ai_class"] in {"WATCHLIST", "HIGH"}
        or event.get("ml_risk_class") == "High"
    ]
    total = len(events)
    reduction = (1 - len(retained) / total) * 100 if total else 0.0
    avg_confidence = sum(event["ai_confidence"] for event in events) / total if total else 0.0
    ml_confidences = [event.get("ml_confidence") for event in events if event.get("ml_confidence") is not None]
    avg_ml_confidence = sum(ml_confidences) / len(ml_confidences) if ml_confidences else 0.0
    highest = events[0] if events else None
    ml_high = sum(1 for event in events if event.get("ml_risk_class") == "High")
    ml_available = sum(1 for event in events if event.get("ml_status") == "available")
    return {
        "raw_events": total,
        "objects_analyzed": total_objects,
        "after_filter": len(retained),
        "objects_removed": max(0, total - len(retained)),
        "reduction_pct": round(reduction, 1),
        "avg_confidence_pct": round(avg_confidence, 1),
        "avg_ml_confidence_pct": round(avg_ml_confidence, 1),
        "by_class": by_class,
        "highest_priority_event": highest,
        "ml": {
            "model_available": ml_available > 0,
            "events_scored_by_ml": ml_available,
            "high_risk_ml": ml_high,
            "degraded_count": total - ml_available,
        },
        "pipeline_stages": [
            {"name": "Raw Data", "count": total_objects, "kept_pct": 100},
            {"name": "Feature Engineering", "count": total, "kept_pct": round(total / max(1, total_objects) * 100, 1)},
            {"name": "Foster 2D Probability", "count": total, "kept_pct": 100},
            {"name": "ML Classification", "count": total, "kept_pct": 100},
            {"name": "Watchlist", "count": len(retained), "kept_pct": round(100 - reduction, 1)},
            {"name": "Action Plan", "count": sum(1 for event in retained if event["risk_level"] in {"High", "Critical"}), "kept_pct": 100},
        ],
        "briefing": _mission_briefing(events, total_objects, retained),
    }


def optimize_maneuver(event: dict[str, Any], target_pc: float = 1e-6) -> dict[str, Any]:
    current_pc = max(float(event["probability_of_collision"]), 1e-12)
    miss_distance_m = float(event["miss_distance_m"])
    relative_velocity_m_s = float(event["relative_velocity_km_s"]) * 1000.0
    hbr_m = float(event.get("combined_hard_body_radius_m", 10.0))
    tca = datetime.fromisoformat(event["tca"].replace("Z", "+00:00"))
    lead_time_s = max(1_800.0, min(86_400.0, (tca - datetime.now(timezone.utc)).total_seconds()))

    best_delta_v = 5.0
    best_pc = current_pc
    best_miss = miss_distance_m
    for step in range(1, 700):
        delta_v = step * 0.01
        shifted_miss = miss_distance_m + delta_v * lead_time_s * 0.42
        pc_after = foster_2d_probability(
            shifted_miss,
            relative_velocity_m_s,
            hbr_m,
            sigma_radial_m=event["covariance"]["radial_m"],
            sigma_intrack_m=event["covariance"]["intrack_m"],
            sigma_crosstrack_m=event["covariance"]["crosstrack_m"],
        )
        best_delta_v = delta_v
        best_pc = pc_after
        best_miss = shifted_miss
        if pc_after <= target_pc:
            break

    wet_mass_kg = 420.0 if event["primary"]["category"] == "active" else 260.0
    fuel_kg = wet_mass_kg * (1 - math.exp(-best_delta_v / (305.0 * 9.80665)))
    reduction = (1 - best_pc / current_pc) * 100
    burn_time = max(datetime.now(timezone.utc) + timedelta(minutes=45), tca - timedelta(hours=2))
    return {
        "event_id": event["id"],
        "recommended_action": "Schedule avoidance burn" if current_pc >= 1e-4 else "Prepare maneuver plan and continue monitoring",
        "burn_direction": "normal" if event["features"]["inclination_difference_deg"] > 6 else "prograde",
        "burn_time_utc": burn_time.isoformat(),
        "delta_v_m_s": round(best_delta_v, 3),
        "fuel_cost_kg": round(fuel_kg, 4),
        "probability_before": current_pc,
        "probability_after": best_pc,
        "miss_distance_before_m": round(miss_distance_m, 2),
        "miss_distance_after_m": round(best_miss, 2),
        "risk_reduction_pct": round(max(0.0, reduction), 2),
        "mission_impact": "Low fuel impact; review attitude and payload constraints before uplink.",
        "trajectory": {
            "before": _trajectory_profile(event, miss_distance_m),
            "after": _trajectory_profile(event, best_miss),
        },
    }


def _event_from_pair(
    a: SpaceObject,
    b: SpaceObject,
    cell: RiskCell,
    event_index: int,
    now: datetime,
    horizon_hours: int,
    cell_index: int,
) -> dict[str, Any]:
    altitude_diff = abs(a.altitude_km - b.altitude_km)
    inclination_diff = abs(a.inclination_deg - b.inclination_deg)
    phase_gap = abs((a.orbit.phase_rad - b.orbit.phase_rad + math.pi) % (2 * math.pi) - math.pi)
    risk_pressure = (a.future_risk + b.future_risk + cell.probability) / 3
    category_pressure = 1.18 if "debris" in {a.category, b.category} else 0.82
    miss_distance_m = max(
        42.0,
        120.0 + altitude_diff * 7.5 + inclination_diff * 58.0 + phase_gap * 210.0 - risk_pressure * 260.0,
    )
    relative_velocity = max(
        0.08,
        abs(a.velocity_kms - b.velocity_kms) + math.sin(math.radians(min(90.0, inclination_diff))) * ((a.velocity_kms + b.velocity_kms) / 2),
    )
    sigma_radial = 45.0 + cell.uncertainty * 90.0 + category_pressure * 18.0
    sigma_intrack = 190.0 + cell.untracked_density * 340.0 + altitude_diff * 0.08
    sigma_crosstrack = 85.0 + inclination_diff * 6.0 + cell.forecast_delta * 160.0
    hard_body_radius = 10.0 + (3.0 if a.category == "active" else 1.5) + (3.0 if b.category == "active" else 1.5)
    pc = foster_2d_probability(
        miss_distance_m,
        relative_velocity * 1000.0,
        hard_body_radius,
        sigma_radial_m=sigma_radial,
        sigma_intrack_m=sigma_intrack,
        sigma_crosstrack_m=sigma_crosstrack,
    )
    risk_level = classify_probability(pc)
    confidence = confidence_from_features(pc, sigma_radial + sigma_intrack + sigma_crosstrack, miss_distance_m)
    priority = min(100.0, RISK_PRIORITY[risk_level] + confidence * 0.11 + min(12.0, -math.log10(max(pc, 1e-12)) * 1.4))
    tca_hours = 2 + ((event_index * 7 + cell_index * 3) % max(3, horizon_hours - 1))
    tca = now + timedelta(hours=tca_hours)
    contributors = _contributors(pc, miss_distance_m, relative_velocity, cell, inclination_diff)
    return {
        "id": f"CJ-PENDING-{event_index}",
        "tca": tca.isoformat(),
        "primary": _object_summary(a),
        "secondary": _object_summary(b),
        "obj_a": _object_summary(a),
        "obj_b": _object_summary(b),
        "miss_distance_m": round(miss_distance_m, 2),
        "miss_distance_km": round(miss_distance_m / 1000.0, 5),
        "relative_velocity_km_s": round(relative_velocity, 4),
        "probability_of_collision": pc,
        "pc": pc,
        "pc_scientific": f"{pc:.3e}",
        "risk_level": risk_level,
        "physics_risk": risk_level,
        "ai_class": AI_CLASS_BY_RISK[risk_level],
        "ai_confidence": confidence,
        "priority_score": round(priority, 1),
        "suggested_action": _suggested_action(risk_level),
        "combined_hard_body_radius_m": round(hard_body_radius, 2),
        "covariance": {
            "radial_m": round(sigma_radial, 2),
            "intrack_m": round(sigma_intrack, 2),
            "crosstrack_m": round(sigma_crosstrack, 2),
            "norm_m": round(sigma_radial + sigma_intrack + sigma_crosstrack, 2),
        },
        "features": {
            "altitude_difference_km": round(altitude_diff, 2),
            "inclination_difference_deg": round(inclination_diff, 3),
            "orbit_shell": cell.band,
            "risk_cell_probability": cell.probability,
            "untracked_density": cell.untracked_density,
            "forecast_delta": cell.forecast_delta,
        },
        "ai_contributors": contributors,
        "ai_explanation": _explanation(risk_level, contributors),
        "encounter_plane": {
            "x_axis": "relative radial",
            "y_axis": "relative in-track",
            "uncertainty_ellipse_m": [round(sigma_radial, 2), round(sigma_intrack, 2)],
        },
    }


def _cell_from_objects(a: SpaceObject, b: SpaceObject, index: int) -> RiskCell:
    probability = min(0.98, max(a.future_risk, b.future_risk))
    severity = "severe" if probability > 0.72 else "elevated" if probability > 0.52 else "moderate" if probability > 0.33 else "low"
    return RiskCell(
        id=f"SYN-CELL-{index}",
        band=a.band,
        altitude_km=round((a.altitude_km + b.altitude_km) / 2, 2),
        inclination_deg=round((a.inclination_deg + b.inclination_deg) / 2, 2),
        raan_deg=round((a.orbit.raan_deg + b.orbit.raan_deg) / 2, 2),
        severity=severity,  # type: ignore[arg-type]
        probability=round(probability, 4),
        density=round((a.debris_density + b.debris_density) / 2, 4),
        untracked_density=round(max(a.debris_density, b.debris_density), 4),
        forecast_delta=round((a.future_risk + b.future_risk) / 3, 4),
        uncertainty=0.34,
        contributors=[a.name, b.name],
        explanation=f"{a.band} screening pair derived from nearby altitude and inclination geometry.",
    )


def _object_summary(obj: SpaceObject) -> dict[str, Any]:
    """
    Build a summary dict for a space object.
    
    Includes the canonical 'object_type' field that maps to the frontend OBJECT_TYPE constants.
    This ensures identity consistency between backend and frontend.
    
    object_type mapping:
      active, payload, spacecraft → ACTIVE_SATELLITE
      debris, fragment           → SPACE_DEBRIS
      rocket_body, r/b           → ROCKET_BODY
      unknown or other           → UNKNOWN
    """
    category = (obj.category or "unknown").lower().strip()
    if category in ("active", "payload", "spacecraft"):
        object_type = "ACTIVE_SATELLITE"
    elif category in ("debris", "fragment"):
        object_type = "SPACE_DEBRIS"
    elif category in ("rocket_body", "rocket body", "r/b", "rocket"):
        object_type = "ROCKET_BODY"
    else:
        object_type = "UNKNOWN"
    
    return {
        "id": obj.id,
        "name": obj.name,
        "category": obj.category,
        "object_type": object_type,
        "band": obj.band,
        "orbit_type": obj.orbit_type,
        "altitude_km": obj.altitude_km,
        "inclination_deg": obj.inclination_deg,
        "velocity_kms": obj.velocity_kms,
        "collision_probability": obj.collision_probability,
        "future_risk": obj.future_risk,
    }


def _contributors(pc: float, miss_m: float, rel_vel: float, cell: RiskCell, inclination_diff: float) -> list[dict[str, Any]]:
    raw = [
        ("collision_probability", min(42.0, -math.log10(max(pc, 1e-12)) * 3.1)),
        ("miss_distance", min(34.0, 900.0 / max(120.0, miss_m) * 24.0)),
        ("relative_velocity", min(28.0, rel_vel * 2.1)),
        ("covariance_uncertainty", cell.uncertainty * 28.0),
        ("untracked_density", cell.untracked_density * 22.0),
        ("inclination_crossing", min(18.0, inclination_diff * 0.55)),
    ]
    total = sum(value for _, value in raw) or 1.0
    return [
        {"feature": name, "contribution_pct": round(value / total * 100, 1), "value": round(value, 4)}
        for name, value in sorted(raw, key=lambda item: item[1], reverse=True)[:5]
    ]


def _suggested_action(risk_level: str) -> str:
    return {
        "Critical": "Immediate operator review and maneuver preparation required.",
        "High": "Schedule conjunction review and prepare avoidance maneuver options.",
        "Medium": "Add to analyst watchlist and refresh covariance before TCA.",
        "Low": "Continue automated monitoring.",
        "Safe": "No operator action required.",
    }[risk_level]


def _explanation(risk_level: str, contributors: list[dict[str, Any]]) -> str:
    factors = ", ".join(item["feature"].replace("_", " ") for item in contributors[:3])
    return f"{risk_level} classification is driven primarily by {factors}. The AI confidence reflects covariance quality, probability signal, and encounter geometry stability."


def _mission_briefing(events: list[dict[str, Any]], total_objects: int, retained: list[dict[str, Any]]) -> str:
    if not events:
        return f"{total_objects:,} objects analyzed. No conjunctions currently require analyst attention."
    highest = events[0]
    return (
        f"{total_objects:,} objects analyzed. {len(retained)} conjunctions require analyst attention. "
        f"Highest priority is {highest['primary']['name']} versus {highest['secondary']['name']} "
        f"with Pc {highest['pc_scientific']} and priority {highest['priority_score']}/100. "
        f"Recommended action: {highest['suggested_action']}"
    )


def _trajectory_profile(event: dict[str, Any], miss_distance_m: float) -> list[dict[str, float]]:
    relative_velocity_m_s = max(1.0, float(event["relative_velocity_km_s"]) * 1000.0)
    encounter_width_s = max(90.0, min(900.0, miss_distance_m / relative_velocity_m_s * 120.0 + 240.0))
    return [
        {"t_min": -30, "separation_m": round(math.hypot(miss_distance_m, relative_velocity_m_s * encounter_width_s * 0.12), 2)},
        {"t_min": -15, "separation_m": round(math.hypot(miss_distance_m, relative_velocity_m_s * encounter_width_s * 0.055), 2)},
        {"t_min": 0, "separation_m": round(miss_distance_m, 2)},
        {"t_min": 15, "separation_m": round(math.hypot(miss_distance_m, relative_velocity_m_s * encounter_width_s * 0.05), 2)},
        {"t_min": 30, "separation_m": round(math.hypot(miss_distance_m, relative_velocity_m_s * encounter_width_s * 0.11), 2)},
    ]
