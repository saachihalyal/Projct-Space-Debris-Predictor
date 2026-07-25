from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any


def mission_report_pdf(summary: dict[str, Any], events: list[dict[str, Any]], analytics: dict[str, Any]) -> bytes:
    lines = [
        "AI-Powered Orbital Risk Intelligence Platform",
        "Mission Conjunction Assessment Report",
        "",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}",
        f"Dataset source: {summary.get('source', 'TLE catalog')}",
        f"Objects tracked: {analytics.get('total_objects', 0):,}",
        f"Active satellites: {analytics.get('active_satellites', 0):,}",
        f"Tracked debris: {analytics.get('debris_objects', 0):,}",
        f"High priority events: {analytics.get('high_priority_events', 0):,}",
        f"Average probability of collision: {analytics.get('average_pc_scientific', '0.000e+00')}",
        "",
        "Executive Briefing",
        summary.get("briefing", "No briefing available."),
        "",
        "Top Conjunctions",
    ]
    for event in events[:10]:
        lines.extend(
            [
                "",
                f"{event['id']} | Priority {event['priority_score']}/100 | {event['risk_level']}",
                f"Primary: {event['primary']['name']} ({event['primary']['band']})",
                f"Secondary: {event['secondary']['name']} ({event['secondary']['band']})",
                f"TCA: {event['tca']}",
                f"Miss distance: {event['miss_distance_m']:.2f} m",
                f"Relative velocity: {event['relative_velocity_km_s']:.3f} km/s",
                f"Foster 2D Pc: {event['pc_scientific']}",
                f"AI confidence: {event['ai_confidence']}%",
                f"Suggested action: {event['suggested_action']}",
            ]
        )
    return simple_pdf(lines, footer="Orbital Risk Intelligence | Conjunction Assessment")


def event_report_pdf(event: dict[str, Any], maneuver: dict[str, Any] | None = None) -> bytes:
    lines = [
        "Conjunction Event Report",
        f"Event ID: {event['id']}",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Objects",
        f"Primary: {event['primary']['name']} | {event['primary']['band']} | {event['primary']['altitude_km']} km",
        f"Secondary: {event['secondary']['name']} | {event['secondary']['band']} | {event['secondary']['altitude_km']} km",
        "",
        "Collision Probability",
        f"TCA: {event['tca']}",
        f"Miss distance: {event['miss_distance_m']:.2f} m",
        f"Relative velocity: {event['relative_velocity_km_s']:.3f} km/s",
        f"Foster 2D Pc: {event['pc_scientific']}",
        f"Risk level: {event['risk_level']}",
        f"Priority score: {event['priority_score']}/100",
        "",
        "Covariance",
        f"Radial: {event['covariance']['radial_m']} m",
        f"In-track: {event['covariance']['intrack_m']} m",
        f"Cross-track: {event['covariance']['crosstrack_m']} m",
        "",
        "Explainable AI",
        event["ai_explanation"],
    ]
    for factor in event["ai_contributors"]:
        lines.append(f"- {factor['feature']}: {factor['contribution_pct']}%")
    lines.extend(["", "Recommended Action", event["suggested_action"]])
    if maneuver:
        lines.extend(
            [
                "",
                "Maneuver Recommendation",
                f"Burn direction: {maneuver['burn_direction']}",
                f"Burn time UTC: {maneuver['burn_time_utc']}",
                f"Delta-V: {maneuver['delta_v_m_s']} m/s",
                f"Fuel cost: {maneuver['fuel_cost_kg']} kg",
                f"Pc before: {maneuver['probability_before']:.3e}",
                f"Pc after: {maneuver['probability_after']:.3e}",
                f"Risk reduction: {maneuver['risk_reduction_pct']}%",
            ]
        )
    return simple_pdf(lines, footer="Orbital Risk Intelligence | Event Report")


def conjunctions_csv(events: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "event_id",
            "primary",
            "secondary",
            "tca",
            "risk_level",
            "priority_score",
            "pc",
            "miss_distance_m",
            "relative_velocity_km_s",
            "ai_confidence",
            "suggested_action",
        ]
    )
    for event in events:
        writer.writerow(
            [
                event["id"],
                event["primary"]["name"],
                event["secondary"]["name"],
                event["tca"],
                event["risk_level"],
                event["priority_score"],
                f"{event['probability_of_collision']:.8e}",
                event["miss_distance_m"],
                event["relative_velocity_km_s"],
                event["ai_confidence"],
                event["suggested_action"],
            ]
        )
    return buffer.getvalue()


def simple_pdf(lines: list[str], footer: str) -> bytes:
    pages: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if len(current) >= 38:
            pages.append(current)
            current = []
        current.append(str(line))
    if current:
        pages.append(current)

    objects: list[bytes] = []
    content_refs: list[int] = []
    for page_number, page_lines in enumerate(pages, start=1):
        stream = _page_stream(page_lines, page_number, len(pages), footer)
        content_refs.append(len(objects) + 1)
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream")

    font_ref = len(objects) + 1
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_ref = len(objects) + 1 + len(pages)
    page_refs: list[int] = []
    for index, content_ref in enumerate(content_refs):
        page_refs.append(len(objects) + 1)
        objects.append(
            (
                f"<< /Type /Page /Parent {pages_ref} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_ref} 0 R >> >> /Contents {content_ref} 0 R >>"
            ).encode("latin-1")
        )
    kids = " ".join(f"{ref} 0 R" for ref in page_refs)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_refs)} >>".encode("latin-1"))
    catalog_ref = len(objects) + 1
    objects.append(f"<< /Type /Catalog /Pages {pages_ref} 0 R >>".encode("latin-1"))

    output = io.BytesIO()
    output.write(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(output.tell())
        output.write(f"{index} 0 obj\n".encode("latin-1"))
        output.write(obj)
        output.write(b"\nendobj\n")
    xref = output.tell()
    output.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    output.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.write(f"{offset:010d} 00000 n \n".encode("latin-1"))
    output.write(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_ref} 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n"
        ).encode("latin-1")
    )
    return output.getvalue()


def _page_stream(lines: list[str], page_number: int, page_count: int, footer: str) -> bytes:
    commands = ["BT", "/F1 18 Tf", "72 730 Td", f"({_escape(lines[0] if lines else 'Report')}) Tj"]
    y_offset = -28
    for index, line in enumerate(lines[1:], start=1):
        font_size = 13 if line and not line.startswith("-") else 10
        if line == "":
            y_offset -= 10
            continue
        commands.append(f"/F1 {font_size} Tf")
        commands.append(f"0 {y_offset} Td")
        commands.append(f"({_escape(line[:104])}) Tj")
        y_offset = -18
    commands.extend(
        [
            "/F1 8 Tf",
            "0 -28 Td",
            f"({_escape(footer)} | Page {page_number} of {page_count}) Tj",
            "ET",
        ]
    )
    return "\n".join(commands).encode("latin-1", errors="replace")


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
