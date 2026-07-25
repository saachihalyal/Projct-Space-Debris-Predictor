from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from app.models import ForecastFrame, ForecastResponse, RiskCell, SpaceObject

try:
    import torch
except Exception:  # pragma: no cover - optional dependency
    torch = None


RISK_LEVELS = [
    (0.33, "low"),
    (0.52, "moderate"),
    (0.72, "elevated"),
    (1.01, "severe"),
]


def risk_level(value: float) -> str:
    for threshold, label in RISK_LEVELS:
        if value < threshold:
            return label
    return "severe"


def build_risk_cells(objects: list[SpaceObject], forecast_hours: int = 0) -> list[RiskCell]:
    buckets: dict[tuple[str, int, int], list[SpaceObject]] = defaultdict(list)
    for obj in objects:
        altitude_bin = int(round(obj.altitude_km / 400.0) * 400)
        inclination_bin = int(round(obj.inclination_deg / 15.0) * 15)
        buckets[(obj.band, altitude_bin, inclination_bin)].append(obj)

    cells: list[RiskCell] = []
    for index, ((band, altitude_bin, inclination_bin), members) in enumerate(buckets.items()):
        if len(members) < 3 and band != "GEO":
            continue

        density = min(1.0, len(members) / (34 if band == "LEO" else 18))
        debris_ratio = sum(1 for obj in members if obj.category == "debris") / max(1, len(members))
        mean_collision = float(np.mean([obj.collision_probability for obj in members]))
        untracked_density = min(1.0, 0.18 + debris_ratio * 0.46 + density * 0.28)
        altitude_pressure = orbital_pressure(float(altitude_bin), band)
        forecast_delta = forecast_growth(float(altitude_bin), float(inclination_bin), debris_ratio, forecast_hours)
        probability = score_probability(
            density=density,
            debris_ratio=debris_ratio,
            mean_collision=mean_collision,
            untracked_density=untracked_density,
            altitude_pressure=altitude_pressure,
            forecast_delta=forecast_delta,
        )
        uncertainty = min(0.95, 0.16 + untracked_density * 0.55 + forecast_hours / 420)

        contributors = sorted(members, key=lambda obj: obj.collision_probability, reverse=True)[:4]
        explanation = build_explanation(band, altitude_bin, inclination_bin, debris_ratio, density, forecast_delta)
        cells.append(
            RiskCell(
                id=f"RISK-{band}-{altitude_bin}-{inclination_bin}-{index}",
                band=band,  # type: ignore[arg-type]
                altitude_km=float(altitude_bin),
                inclination_deg=float(inclination_bin),
                raan_deg=float((index * 47 + altitude_bin * 0.03) % 360),
                severity=risk_level(probability),  # type: ignore[arg-type]
                probability=round(probability, 4),
                density=round(density, 4),
                untracked_density=round(untracked_density, 4),
                forecast_delta=round(forecast_delta, 4),
                uncertainty=round(uncertainty, 4),
                contributors=[obj.name for obj in contributors],
                explanation=explanation,
            )
        )

    cells.sort(key=lambda cell: cell.probability, reverse=True)
    return cells[:48]


def score_probability(
    *,
    density: float,
    debris_ratio: float,
    mean_collision: float,
    untracked_density: float,
    altitude_pressure: float,
    forecast_delta: float,
) -> float:
    features = np.array([density, debris_ratio, mean_collision, untracked_density, altitude_pressure, forecast_delta], dtype=np.float32)
    if torch is not None:
        tensor = torch.tensor(features)
        weights = torch.tensor([1.45, 1.08, 1.62, 0.86, 0.94, 0.74])
        value = torch.sigmoid(torch.dot(tensor, weights) - 1.52).item()
        return float(max(0.03, min(0.99, value)))

    raw = (
        density * 0.28
        + debris_ratio * 0.2
        + mean_collision * 0.25
        + untracked_density * 0.15
        + altitude_pressure * 0.18
        + forecast_delta * 0.16
    )
    return float(max(0.03, min(0.99, raw)))


def orbital_pressure(altitude_km: float, band: str) -> float:
    leo = math.exp(-((altitude_km - 850) / 520) ** 2)
    geo = math.exp(-((altitude_km - 35_800) / 1_400) ** 2)
    meo = math.exp(-((altitude_km - 20_400) / 2_600) ** 2)
    band_weight = {"LEO": 1.0, "MEO": 0.62, "GEO": 0.72, "HEO": 0.42}.get(band, 0.5)
    return min(1.0, band_weight * max(leo, geo, meo))


def forecast_growth(altitude_km: float, inclination_deg: float, debris_ratio: float, forecast_hours: int) -> float:
    if forecast_hours <= 0:
        return 0.0
    temporal = min(1.0, forecast_hours / 168)
    congestion_wave = 0.5 + 0.5 * math.sin(forecast_hours / 18 + altitude_km / 950 + inclination_deg / 19)
    fragmentation_memory = math.exp(-((altitude_km - 850) / 620) ** 2) * (0.3 + debris_ratio)
    return min(1.0, temporal * (0.26 + 0.38 * congestion_wave + 0.42 * fragmentation_memory))


def build_explanation(
    band: str,
    altitude_bin: int,
    inclination_bin: int,
    debris_ratio: float,
    density: float,
    forecast_delta: float,
) -> str:
    drivers: list[str] = []
    if density > 0.55:
        drivers.append("dense tracked-object traffic")
    if debris_ratio > 0.28:
        drivers.append("fragmentation debris concentration")
    if forecast_delta > 0.35:
        drivers.append("forecasted congestion growth")
    if not drivers:
        drivers.append("moderate orbital crossing activity")
    driver_text = ", ".join(drivers)
    return (
        f"{band} risk near {altitude_bin:,} km and {inclination_bin} deg inclination is elevated by "
        f"{driver_text}. The model also inflates uncertainty for untracked centimeter-scale debris."
    )


def build_forecast(objects: list[SpaceObject], horizon_hours: int = 168, steps: int = 8) -> ForecastResponse:
    horizon_hours = max(1, min(336, horizon_hours))
    steps = max(2, min(24, steps))
    frames: list[ForecastFrame] = []

    for step in range(steps):
        hour = round(step * horizon_hours / (steps - 1))
        cells = build_risk_cells(objects, forecast_hours=hour)
        global_risk = float(np.mean([cell.probability for cell in cells[:12]]) if cells else 0.0)
        tracked_density = min(1.0, len(objects) / 1_200)
        frames.append(
            ForecastFrame(
                hour=hour,
                global_risk=round(global_risk, 4),
                tracked_density=round(tracked_density, 4),
                cells=cells[:28],
            )
        )

    return ForecastResponse(
        generated_at=datetime.now(timezone.utc).isoformat(),
        horizon_hours=horizon_hours,
        frames=frames,
    )

