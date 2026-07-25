from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Band = Literal["LEO", "MEO", "GEO", "HEO"]
Category = Literal["active", "debris", "payload", "rocket_body", "unknown"]
RiskLevel = Literal["low", "moderate", "elevated", "severe"]


class OrbitVisual(BaseModel):
    visual_radius: float
    inclination_deg: float
    raan_deg: float
    phase_rad: float
    angular_rate: float
    eccentricity: float


class SpaceObject(BaseModel):
    id: str
    name: str
    category: Category
    band: Band
    orbit_type: str
    altitude_km: float
    inclination_deg: float
    velocity_kms: float
    collision_probability: float
    debris_density: float
    future_risk: float
    position: list[float]
    orbit: OrbitVisual


class RiskCell(BaseModel):
    id: str
    band: Band
    altitude_km: float
    inclination_deg: float
    raan_deg: float
    severity: RiskLevel
    probability: float
    density: float
    untracked_density: float
    forecast_delta: float
    uncertainty: float
    contributors: list[str]
    explanation: str


class SnapshotStats(BaseModel):
    tracked_objects: int
    active_satellites: int
    debris_objects: int
    leo: int
    meo: int
    geo: int
    global_risk: float = Field(ge=0, le=1)
    forecast_trend: float
    data_latency_seconds: float


class CatalogSnapshot(BaseModel):
    generated_at: str
    source: str
    tle_epoch: str | None
    stats: SnapshotStats
    objects: list[SpaceObject]
    risk_cells: list[RiskCell]


class ForecastFrame(BaseModel):
    hour: int
    global_risk: float
    tracked_density: float
    cells: list[RiskCell]


class ForecastResponse(BaseModel):
    generated_at: str
    horizon_hours: int
    frames: list[ForecastFrame]

