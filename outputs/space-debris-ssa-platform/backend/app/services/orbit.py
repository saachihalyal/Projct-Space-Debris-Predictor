from __future__ import annotations

import math
import random
from datetime import datetime, timezone

import numpy as np
from sgp4.api import Satrec, jday

from app.models import OrbitVisual, SpaceObject
from app.services.tle_provider import TleRecord


EARTH_RADIUS_KM = 6378.137


def classify_band(altitude_km: float) -> str:
    if altitude_km < 2_000:
        return "LEO"
    if altitude_km < 30_000:
        return "MEO"
    if altitude_km < 45_000:
        return "GEO"
    return "HEO"


def category_from_record(record: TleRecord) -> str:
    """
    Determine the object category from the TLE record.
    
    Uses the source_group FIRST (most authoritative), then falls back to name heuristics.
    This ensures objects from debris groups are always classified as debris,
    regardless of whether their name contains "DEB".
    """
    source = (record.source_group or "").lower()
    name = (record.name or "").lower()
    lowered = f"{name} {source}"
    
    # 1. Source group is most authoritative
    if "debris" in source:
        return "debris"
    if "stations" in source or "visual" in source or "weather" in source or "gps_ops" in source:
        return "active"
    
    # 2. Check for rocket body
    if "rocket" in lowered or "r/b" in lowered:
        return "rocket_body"
    
    # 3. Check for debris in name
    if "deb" in name or "debris" in name or "fragment" in name:
        return "debris"
    
    # 4. Check for known debris family fragments
    # Even if named "IRIDIUM 33" (without DEB), if it's from a debris source group
    # it should be classified as debris
    if "debris" in lowered:
        return "debris"
    
    return "active"


def orbit_type_for(band: str, inclination_deg: float) -> str:
    if band == "GEO":
        return "Geostationary belt"
    if band == "MEO":
        return "Navigation/MEO shell"
    if inclination_deg > 80:
        return "Polar LEO"
    if inclination_deg > 45:
        return "High-inclination LEO"
    return "Low-inclination LEO"


def visual_radius_for_altitude(altitude_km: float) -> float:
    if altitude_km <= 2_000:
        return 2.22 + altitude_km / 1_850
    if altitude_km <= 30_000:
        return 3.55 + (altitude_km - 2_000) / 3_400
    return 11.75 + min(5.5, (altitude_km - 30_000) / 2_500)


def propagate_records(records: list[TleRecord], limit: int, now: datetime | None = None) -> tuple[list[SpaceObject], str | None]:
    now = now or datetime.now(timezone.utc)
    jd, fr = jday(now.year, now.month, now.day, now.hour, now.minute, now.second + now.microsecond / 1e6)
    objects: list[SpaceObject] = []
    tle_epoch: str | None = None

    for index, record in enumerate(records[:limit]):
        try:
            sat = Satrec.twoline2rv(record.line1, record.line2)
            error, position_km, velocity_kms = sat.sgp4(jd, fr)
            if error != 0:
                continue
            position = np.asarray(position_km, dtype=float)
            velocity = np.asarray(velocity_kms, dtype=float)
            radius = float(np.linalg.norm(position))
            altitude = max(120.0, radius - EARTH_RADIUS_KM)
            speed = float(np.linalg.norm(velocity))
            band = classify_band(altitude)
            inclination = math.degrees(float(sat.inclo))
            raan = math.degrees(float(sat.nodeo))
            eccentricity = float(sat.ecco)
            phase = math.atan2(float(position[2]), float(position[0]))
            angular_rate = max(0.003, min(0.08, abs(float(sat.no_kozai)) * 0.35))
            category = category_from_record(record)
            debris_density = estimate_local_debris_density(altitude, inclination, category)
            collision_probability = estimate_collision_probability(altitude, inclination, category, debris_density)
            future_risk = min(1.0, collision_probability * (1.18 if band == "LEO" else 1.08) + debris_density * 0.22)

            if tle_epoch is None:
                tle_epoch = record.line1[18:32].strip()

            objects.append(
                SpaceObject(
                    id=f"{record.line1[2:7].strip() or index}-{index}",
                    name=record.name,
                    category=category,  # type: ignore[arg-type]
                    band=band,  # type: ignore[arg-type]
                    orbit_type=orbit_type_for(band, inclination),
                    altitude_km=round(altitude, 2),
                    inclination_deg=round(inclination, 3),
                    velocity_kms=round(speed, 4),
                    collision_probability=round(collision_probability, 4),
                    debris_density=round(debris_density, 4),
                    future_risk=round(future_risk, 4),
                    position=[round(float(v), 3) for v in position],
                    orbit=OrbitVisual(
                        visual_radius=round(visual_radius_for_altitude(altitude), 4),
                        inclination_deg=round(inclination, 3),
                        raan_deg=round(raan, 3),
                        phase_rad=round(phase, 5),
                        angular_rate=round(angular_rate, 5),
                        eccentricity=round(eccentricity, 6),
                    ),
                )
            )
        except Exception:
            continue

    if len(objects) < min(120, limit):
        objects.extend(build_synthetic_objects(limit - len(objects), len(objects)))

    return objects[:limit], tle_epoch


def estimate_local_debris_density(altitude_km: float, inclination_deg: float, category: str) -> float:
    leo_fragmentation = math.exp(-((altitude_km - 820) / 420) ** 2)
    sun_sync = math.exp(-((inclination_deg - 98) / 11) ** 2)
    geo_belt = math.exp(-((altitude_km - 35_786) / 1_800) ** 2)
    base = 0.08 + 0.42 * leo_fragmentation + 0.22 * sun_sync + 0.26 * geo_belt
    if category == "debris":
        base += 0.22
    return max(0.02, min(0.98, base))


def estimate_collision_probability(altitude_km: float, inclination_deg: float, category: str, debris_density: float) -> float:
    band_pressure = 0.45 * math.exp(-((altitude_km - 780) / 500) ** 2)
    crossing_pressure = 0.24 * math.exp(-((inclination_deg - 86) / 22) ** 2)
    category_pressure = 0.16 if category == "debris" else 0.06
    score = 0.04 + debris_density * 0.38 + band_pressure + crossing_pressure + category_pressure
    return max(0.01, min(0.99, score))


def build_synthetic_objects(count: int, offset: int = 0) -> list[SpaceObject]:
    rng = random.Random(77291 + offset)
    objects: list[SpaceObject] = []
    for i in range(max(0, count)):
        roll = rng.random()
        if roll < 0.72:
            band = "LEO"
            altitude = rng.choice([510, 630, 780, 920, 1_120, 1_420]) + rng.uniform(-95, 95)
            inclination = rng.choice([28.5, 51.6, 74.0, 82.5, 97.8]) + rng.uniform(-4, 4)
            speed = rng.uniform(7.2, 7.9)
        elif roll < 0.9:
            band = "MEO"
            altitude = rng.choice([20_200, 23_220, 26_600]) + rng.uniform(-650, 650)
            inclination = rng.choice([55, 63, 64.8]) + rng.uniform(-4, 4)
            speed = rng.uniform(3.2, 4.4)
        else:
            band = "GEO"
            altitude = 35_786 + rng.uniform(-520, 520)
            inclination = rng.uniform(0.0, 8.5)
            speed = rng.uniform(2.9, 3.2)

        category = "debris" if rng.random() < (0.36 if band == "LEO" else 0.18) else "active"
        debris_density = estimate_local_debris_density(altitude, inclination, category)
        collision_probability = estimate_collision_probability(altitude, inclination, category, debris_density)
        radius = visual_radius_for_altitude(altitude)
        phase = rng.uniform(0, math.tau)
        raan = rng.uniform(0, 360)

        objects.append(
            SpaceObject(
                id=f"SYN-{offset + i:05d}",
                name=("DEBRIS FIELD " if category == "debris" else "SSA OBJECT ") + f"{offset + i:05d}",
                category=category,  # type: ignore[arg-type]
                band=band,  # type: ignore[arg-type]
                orbit_type=orbit_type_for(band, inclination),
                altitude_km=round(altitude, 2),
                inclination_deg=round(inclination, 3),
                velocity_kms=round(speed, 4),
                collision_probability=round(collision_probability, 4),
                debris_density=round(debris_density, 4),
                future_risk=round(min(1.0, collision_probability * rng.uniform(1.03, 1.22)), 4),
                position=[0.0, 0.0, 0.0],
                orbit=OrbitVisual(
                    visual_radius=round(radius, 4),
                    inclination_deg=round(inclination, 3),
                    raan_deg=round(raan, 3),
                    phase_rad=round(phase, 5),
                    angular_rate=round(0.003 + 0.07 / max(1.0, radius), 5),
                    eccentricity=round(rng.uniform(0.0001, 0.012), 6),
                ),
            )
        )
    return objects

