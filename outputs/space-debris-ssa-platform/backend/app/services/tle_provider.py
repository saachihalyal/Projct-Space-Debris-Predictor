from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import httpx


CELESTRAK_GROUPS = {
    "stations": "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle",
    "visual": "https://celestrak.org/NORAD/elements/gp.php?GROUP=visual&FORMAT=tle",
    "weather": "https://celestrak.org/NORAD/elements/gp.php?GROUP=weather&FORMAT=tle",
    "geo": "https://celestrak.org/NORAD/elements/gp.php?GROUP=geo&FORMAT=tle",
    "gps_ops": "https://celestrak.org/NORAD/elements/gp.php?GROUP=gps-ops&FORMAT=tle",
    "iridium_debris": "https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium-33-debris&FORMAT=tle",
    "cosmos_debris": "https://celestrak.org/NORAD/elements/gp.php?GROUP=cosmos-2251-debris&FORMAT=tle",
}


FALLBACK_TLES = """VANGUARD 1
1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753
2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667
ISS (ZARYA)
1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9005
2 25544  51.6400  22.5000 0006703  45.1000  31.2000 15.50000000400000
NOAA 19
1 33591U 09005A   24001.50000000  .00000110  00000+0  86100-4 0  9991
2 33591  99.1900  20.4000 0014500  73.1000 287.2000 14.12400000770000
GOES 16
1 41866U 16071A   24001.00000000 -.00000260  00000+0  00000+0 0  9994
2 41866   0.0300  80.1000 0001200  93.1000 211.5000  1.00270000 26000
GALILEO 5
1 40128U 14050A   24001.00000000 -.00000055  00000+0  00000+0 0  9998
2 40128  49.9000 121.0000 0003000  18.0000 342.0000  1.70474000 57000
IRIDIUM 33 DEB
1 33772U 97051DV  24001.00000000  .00000410  00000+0  12622-3 0  9998
2 33772  86.3900 183.9000 0018000 215.0000 145.0000 14.39000000750000
COSMOS 2251 DEB
1 34420U 93036SV  24001.00000000  .00000900  00000+0  23801-3 0  9992
2 34420  74.0000  13.7000 0021000  39.0000 321.0000 14.48000000780000
"""


@dataclass(frozen=True)
class TleRecord:
    name: str
    line1: str
    line2: str
    source_group: str


class TleProvider:
    def __init__(self, ttl_seconds: int = 900) -> None:
        self.ttl_seconds = ttl_seconds
        self._cached: list[TleRecord] | None = None
        self._cached_at = 0.0
        self._source = "offline fallback"

    @property
    def source(self) -> str:
        return self._source

    @property
    def latency_seconds(self) -> float:
        if not self._cached_at:
            return 0.0
        return max(0.0, time.time() - self._cached_at)

    async def get_catalog(self, limit: int = 900) -> list[TleRecord]:
        if self._cached and time.time() - self._cached_at < self.ttl_seconds:
            return select_balanced_records(self._cached, limit)

        fetched = await self._fetch_live()
        if fetched:
            self._cached = fetched
            self._cached_at = time.time()
            self._source = "CelesTrak live GP/TLE"
            return select_balanced_records(self._cached, limit)

        self._cached = parse_tle_text(FALLBACK_TLES, "fallback")
        self._cached_at = time.time()
        self._source = "offline fallback TLE plus synthetic expansion"
        return select_balanced_records(self._cached, limit)

    async def _fetch_live(self) -> list[TleRecord]:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            tasks = [client.get(url) for url in CELESTRAK_GROUPS.values()]
            responses = await asyncio.gather(*tasks, return_exceptions=True)

        records: list[TleRecord] = []
        for group_name, response in zip(CELESTRAK_GROUPS, responses):
            if isinstance(response, Exception) or response.status_code >= 400:
                continue
            records.extend(parse_tle_text(response.text, group_name))
        return records


def parse_tle_text(text: str, group_name: str) -> list[TleRecord]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    records: list[TleRecord] = []
    i = 0
    while i + 2 < len(lines):
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            records.append(
                TleRecord(
                    name=lines[i][:80],
                    line1=lines[i + 1],
                    line2=lines[i + 2],
                    source_group=group_name,
                )
            )
            i += 3
        else:
            i += 1
    return records


def select_balanced_records(records: list[TleRecord], limit: int) -> list[TleRecord]:
    if len(records) <= limit:
        return records

    debris = [record for record in records if is_debris_record(record)]
    active = [record for record in records if not is_debris_record(record)]
    if not debris:
        return round_robin_by_group(active, limit)

    debris_target = min(len(debris), max(limit // 4, min(limit // 3, len(debris))))
    active_target = max(0, limit - debris_target)
    selected = round_robin_by_group(active, active_target) + round_robin_by_group(debris, debris_target)

    if len(selected) < limit:
        selected_ids = {(record.name, record.line1) for record in selected}
        for record in records:
            key = (record.name, record.line1)
            if key not in selected_ids:
                selected.append(record)
                selected_ids.add(key)
            if len(selected) >= limit:
                break

    return selected[:limit]


def is_debris_record(record: TleRecord) -> bool:
    return "debris" in record.source_group or "deb" in record.name.lower()


def round_robin_by_group(records: list[TleRecord], limit: int) -> list[TleRecord]:
    groups: dict[str, list[TleRecord]] = {}
    for record in records:
        groups.setdefault(record.source_group, []).append(record)

    selected: list[TleRecord] = []
    cursors = {group: 0 for group in groups}
    group_names = sorted(groups)
    while len(selected) < limit:
        added = False
        for group in group_names:
            index = cursors[group]
            if index < len(groups[group]):
                selected.append(groups[group][index])
                cursors[group] += 1
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
    return selected
