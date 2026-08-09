from __future__ import annotations

from datetime import datetime, timezone
import json

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

from app.models import CatalogSnapshot, SnapshotStats
from app.services.conjunction import build_conjunctions, build_smart_filter, optimize_maneuver
from app.services.orbit import propagate_records
from app.services.reports import conjunctions_csv, event_report_pdf, mission_report_pdf
from app.services.risk import build_forecast, build_risk_cells
from app.services.tle_provider import TleProvider
from app.services.ai.conjunction_ml import model_health


app = FastAPI(
    title="AI Space Debris SSA API",
    description="Live TLE ingestion, SGP4 propagation, and AI-inspired orbital risk forecasting.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tle_provider = TleProvider()


async def build_snapshot(limit: int = 850, forecast_hours: int = 0) -> CatalogSnapshot:
    records = await tle_provider.get_catalog(limit=limit)
    objects, tle_epoch = propagate_records(records, limit=limit)
    risk_cells = build_risk_cells(objects, forecast_hours=forecast_hours)

    global_risk = float(np.mean([cell.probability for cell in risk_cells[:12]]) if risk_cells else 0)
    active = sum(1 for obj in objects if obj.category == "active")
    debris = sum(1 for obj in objects if obj.category == "debris")
    stats = SnapshotStats(
        tracked_objects=len(objects),
        active_satellites=active,
        debris_objects=debris,
        leo=sum(1 for obj in objects if obj.band == "LEO"),
        meo=sum(1 for obj in objects if obj.band == "MEO"),
        geo=sum(1 for obj in objects if obj.band == "GEO"),
        global_risk=round(global_risk, 4),
        forecast_trend=round(float(np.mean([cell.forecast_delta for cell in risk_cells[:16]]) if risk_cells else 0), 4),
        data_latency_seconds=round(tle_provider.latency_seconds, 2),
    )

    return CatalogSnapshot(
        generated_at=datetime.now(timezone.utc).isoformat(),
        source=tle_provider.source,
        tle_epoch=tle_epoch,
        stats=stats,
        objects=objects,
        risk_cells=risk_cells,
    )


async def build_event_context(limit: int = 850, forecast_hours: int = 24) -> tuple[CatalogSnapshot, list[dict]]:
    snapshot = await build_snapshot(limit=limit, forecast_hours=forecast_hours)
    events = build_conjunctions(snapshot.objects, snapshot.risk_cells, limit=120)
    return snapshot, events


@app.get("/api/health")
async def health() -> dict:
    snapshot = await build_snapshot(limit=250, forecast_hours=0)
    ml = model_health()
    return {
        "success": True,
        "status": "online",
        "backend_status": "operational",
        "ai_status": "ready" if ml.get("available") else "degraded",
        "database_status": "in-memory catalog cache",
        "dataset_loaded": bool(snapshot.objects),
        "dataset_source": snapshot.source,
        "objects_tracked": snapshot.stats.tracked_objects,
        "risk_cells": len(snapshot.risk_cells),
        "ml_model": {
            "available": ml.get("available", False),
            "name": ml.get("model_name"),
            "algorithm": ml.get("algorithm"),
            "version": ml.get("version"),
            "features": ml.get("features"),
            "metrics": ml.get("metrics"),
            "load_error": ml.get("load_error"),
        },
        "version": app.version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/catalog", response_model=CatalogSnapshot)
async def catalog(limit: int = Query(850, ge=25, le=2_000), forecast_hours: int = Query(0, ge=0, le=336)) -> CatalogSnapshot:
    return await build_snapshot(limit=limit, forecast_hours=forecast_hours)


@app.get("/api/forecast")
async def forecast(horizon_hours: int = Query(168, ge=1, le=336), steps: int = Query(9, ge=2, le=24), limit: int = Query(850, ge=25, le=2_000)):
    records = await tle_provider.get_catalog(limit=limit)
    objects, _ = propagate_records(records, limit=limit)
    return build_forecast(objects, horizon_hours=horizon_hours, steps=steps)


@app.get("/api/system-health")
async def system_health() -> dict:
    snapshot, events = await build_event_context(limit=650, forecast_hours=24)
    high_priority = sum(1 for event in events if event["risk_level"] in {"High", "Critical"})
    ml = model_health()
    return {
        "success": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "backend": "operational",
            "dataset_loaded": True,
            "dataset_source": snapshot.source,
            "objects_tracked": snapshot.stats.tracked_objects,
            "active_satellites": snapshot.stats.active_satellites,
            "debris_objects": snapshot.stats.debris_objects,
            "conjunctions": len(events),
            "high_priority_events": high_priority,
            "ai_status": "ready" if ml.get("available") else "degraded",
            "ml_model": {
                "available": ml.get("available", False),
                "name": ml.get("model_name"),
                "algorithm": ml.get("algorithm"),
                "version": ml.get("version"),
                "features": ml.get("features", []),
                "metrics": ml.get("metrics"),
                "load_error": ml.get("load_error"),
            },
            "gpu_status": "browser WebGL",
            "database_status": "development SQLite-ready cache layer",
            "version": app.version,
        },
        "message": "System health generated successfully.",
    }


@app.get("/api/ml/status")
async def ml_status() -> dict:
    ml = model_health()
    return {
        "success": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": ml,
        "message": "ML model status returned successfully.",
    }


@app.get("/api/objects")
async def objects(
    q: str | None = None,
    band: str | None = None,
    category: str | None = None,
    limit: int = Query(500, ge=25, le=2_000),
) -> dict:
    snapshot = await build_snapshot(limit=limit, forecast_hours=0)
    result = snapshot.objects
    if band:
        result = [obj for obj in result if obj.band.lower() == band.lower()]
    if category:
        result = [obj for obj in result if obj.category.lower() == category.lower()]
    if q:
        query = q.lower()
        result = [obj for obj in result if query in obj.name.lower() or query in obj.id.lower()]
    return {
        "success": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "objects": [obj.model_dump() for obj in result[:limit]],
            "metadata": snapshot.stats.model_dump(),
            "source": snapshot.source,
        },
        "message": "Objects returned successfully.",
    }


@app.get("/api/analytics")
async def analytics(limit: int = Query(850, ge=25, le=2_000)) -> dict:
    snapshot, events = await build_event_context(limit=limit, forecast_hours=24)
    risk_distribution: dict[str, int] = {}
    band_distribution = {"LEO": 0, "MEO": 0, "GEO": 0, "HEO": 0}
    altitude_distribution: dict[str, int] = {}
    for obj in snapshot.objects:
        band_distribution[obj.band] = band_distribution.get(obj.band, 0) + 1
        altitude_key = f"{int(obj.altitude_km // 1000) * 1000}-{int(obj.altitude_km // 1000 + 1) * 1000}"
        altitude_distribution[altitude_key] = altitude_distribution.get(altitude_key, 0) + 1
    for event in events:
        risk_distribution[event["risk_level"]] = risk_distribution.get(event["risk_level"], 0) + 1
    average_pc = float(np.mean([event["probability_of_collision"] for event in events]) if events else 0.0)
    payload = {
        "total_objects": snapshot.stats.tracked_objects,
        "active_satellites": snapshot.stats.active_satellites,
        "debris_objects": snapshot.stats.debris_objects,
        "total_conjunctions": len(events),
        "high_priority_events": sum(1 for event in events if event["risk_level"] in {"High", "Critical"}),
        "average_pc": average_pc,
        "average_pc_scientific": f"{average_pc:.3e}",
        "global_risk": snapshot.stats.global_risk,
        "forecast_trend": snapshot.stats.forecast_trend,
        "smart_filter_reduction_pct": build_smart_filter(events, snapshot.stats.tracked_objects)["reduction_pct"],
        "risk_distribution": risk_distribution,
        "band_distribution": band_distribution,
        "altitude_distribution": altitude_distribution,
        "risk_timeline": [
            {
                "hour": frame.hour,
                "global_risk": frame.global_risk,
                "tracked_density": frame.tracked_density,
            }
            for frame in build_forecast(snapshot.objects, horizon_hours=168, steps=8).frames
        ],
    }
    return {"success": True, "timestamp": datetime.now(timezone.utc).isoformat(), "data": payload}


@app.get("/api/conjunctions")
async def conjunctions(limit: int = Query(100, ge=1, le=200), min_pc: float | None = None, risk: str | None = None) -> dict:
    _, events = await build_event_context(limit=900, forecast_hours=24)
    if min_pc is not None:
        events = [event for event in events if event["probability_of_collision"] >= min_pc]
    if risk:
        events = [event for event in events if event["risk_level"].lower() == risk.lower()]
    return {
        "success": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": events[:limit],
        "message": "Conjunction screening completed successfully.",
    }


@app.get("/api/conjunctions/{event_id}")
async def conjunction_detail(event_id: str) -> dict:
    _, events = await build_event_context(limit=900, forecast_hours=24)
    event = next((item for item in events if item["id"] == event_id), None)
    if not event:
        raise HTTPException(status_code=404, detail="Conjunction event not found.")
    return {"success": True, "timestamp": datetime.now(timezone.utc).isoformat(), "data": event}


@app.get("/api/conjunctions/{event_id}/maneuver")
async def maneuver(event_id: str) -> dict:
    _, events = await build_event_context(limit=900, forecast_hours=24)
    event = next((item for item in events if item["id"] == event_id), None)
    if not event:
        raise HTTPException(status_code=404, detail="Conjunction event not found.")
    return {
        "success": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": optimize_maneuver(event),
        "message": "Maneuver recommendation generated successfully.",
    }


@app.get("/api/smart-filter")
async def smart_filter() -> dict:
    snapshot, events = await build_event_context(limit=900, forecast_hours=24)
    payload = build_smart_filter(events, snapshot.stats.tracked_objects)
    return {
        "success": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": payload,
        "message": "Smart Filter ranking completed successfully.",
    }


@app.get("/api/heatmap")
async def heatmap(mode: str = "risk", forecast_hours: int = Query(24, ge=0, le=336)) -> dict:
    snapshot = await build_snapshot(limit=900, forecast_hours=forecast_hours)
    return {
        "success": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "mode": mode,
            "cells": [cell.model_dump() for cell in snapshot.risk_cells],
            "legend": ["deep blue", "green", "yellow", "orange", "red"],
            "forecast_hours": forecast_hours,
        },
        "message": "Heatmap generated successfully.",
    }


@app.get("/api/reports/mission.pdf")
async def mission_pdf() -> StreamingResponse:
    snapshot, events = await build_event_context(limit=900, forecast_hours=24)
    analytics_payload = (await analytics(limit=900))["data"]
    smart = build_smart_filter(events, snapshot.stats.tracked_objects)
    pdf = mission_report_pdf(
        {"source": snapshot.source, "briefing": smart["briefing"]},
        events,
        analytics_payload,
    )
    return StreamingResponse(
        iter([pdf]),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="orbital-mission-report.pdf"'},
    )


@app.get("/api/reports/conjunctions.csv")
async def conjunction_csv() -> Response:
    _, events = await build_event_context(limit=900, forecast_hours=24)
    return Response(
        content=conjunctions_csv(events),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="conjunctions.csv"'},
    )


@app.get("/api/reports/mission.json")
async def mission_json() -> Response:
    snapshot, events = await build_event_context(limit=900, forecast_hours=24)
    smart = build_smart_filter(events, snapshot.stats.tracked_objects)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "snapshot": snapshot.model_dump(),
        "smart_filter": smart,
        "conjunctions": events,
    }
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="orbital-mission-report.json"'},
    )


@app.get("/api/reports/{event_id}.pdf")
async def event_pdf(event_id: str) -> StreamingResponse:
    _, events = await build_event_context(limit=900, forecast_hours=24)
    event = next((item for item in events if item["id"] == event_id), None)
    if not event:
        raise HTTPException(status_code=404, detail="Conjunction event not found.")
    pdf = event_report_pdf(event, optimize_maneuver(event))
    return StreamingResponse(
        iter([pdf]),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{event_id}-conjunction-report.pdf"'},
    )
