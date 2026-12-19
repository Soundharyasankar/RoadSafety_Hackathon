from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable


@dataclass(frozen=True)
class HotspotConfig:
    rows: int = 3
    columns: int = 3
    medium_event_count: int = 2
    high_event_count: int = 4

    def __post_init__(self) -> None:
        values = (self.rows, self.columns, self.medium_event_count, self.high_event_count)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError("hotspot configuration values must be integers")
        if self.rows < 1 or self.columns < 1:
            raise ValueError("hotspot rows and columns must be positive")
        if self.medium_event_count < 1 or self.high_event_count < 1:
            raise ValueError("hotspot event thresholds must be positive")
        if self.high_event_count < self.medium_event_count:
            raise ValueError("high_event_count must not be below medium_event_count")


@dataclass(frozen=True)
class CameraZone:
    zone_id: str
    x1: int
    y1: int
    x2: int
    y2: int
    row: int
    column: int
    rows: int
    columns: int

    def contains(self, x: float, y: float) -> bool:
        right_edge = self.column == self.columns - 1
        bottom_edge = self.row == self.rows - 1
        x_inside = self.x1 <= x <= self.x2 if right_edge else self.x1 <= x < self.x2
        y_inside = self.y1 <= y <= self.y2 if bottom_edge else self.y1 <= y < self.y2
        return x_inside and y_inside

    def as_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
        }


def create_camera_zones(
    frame_width: int,
    frame_height: int,
    config: HotspotConfig | None = None,
) -> list[CameraZone]:
    """Create row-major rectangular zones covering the complete frame."""
    if (
        isinstance(frame_width, bool)
        or isinstance(frame_height, bool)
        or not isinstance(frame_width, int)
        or not isinstance(frame_height, int)
        or frame_width < 1
        or frame_height < 1
    ):
        raise ValueError("frame dimensions must be positive integers")
    settings = config or HotspotConfig()
    zones: list[CameraZone] = []
    for row in range(settings.rows):
        y1 = row * frame_height // settings.rows
        y2 = (row + 1) * frame_height // settings.rows
        for column in range(settings.columns):
            x1 = column * frame_width // settings.columns
            x2 = (column + 1) * frame_width // settings.columns
            zone_number = row * settings.columns + column + 1
            zones.append(
                CameraZone(
                    zone_id=f"zone-{zone_number}",
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    row=row,
                    column=column,
                    rows=settings.rows,
                    columns=settings.columns,
                )
            )
    return zones


def hotspot_severity(event_count: int, config: HotspotConfig) -> str:
    if event_count <= 0:
        return "NONE"
    if event_count >= config.high_event_count:
        return "HIGH"
    if event_count >= config.medium_event_count:
        return "MEDIUM"
    return "LOW"


def _finite_point(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, dict):
        return None
    x = value.get("x")
    y = value.get("y")
    if (
        isinstance(x, bool)
        or isinstance(y, bool)
        or not isinstance(x, (int, float))
        or not isinstance(y, (int, float))
    ):
        return None
    point = float(x), float(y)
    return point if all(isfinite(component) for component in point) else None


def _valid_track_id(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    )


def _event_dict(event: Any) -> dict[str, Any] | None:
    if isinstance(event, dict):
        return event
    as_dict = getattr(event, "as_dict", None)
    if not callable(as_dict):
        return None
    value = as_dict()
    return value if isinstance(value, dict) else None


def _representative_position(event: dict[str, Any]) -> tuple[float, float] | None:
    for key in ("representative_position", "conflict_position", "position"):
        point = _finite_point(event.get(key))
        if point is not None:
            return point
    return None


class HotspotAnalyzer:
    """Aggregates image-space candidate events into camera zones."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        config: HotspotConfig | None = None,
    ) -> None:
        self.config = config or HotspotConfig()
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.zones = create_camera_zones(frame_width, frame_height, self.config)
        self._zone_by_id = {zone.zone_id: zone for zone in self.zones}

    def zone_for_point(self, x: float, y: float) -> CameraZone | None:
        try:
            point = float(x), float(y)
        except (TypeError, ValueError):
            return None
        if not all(isfinite(component) for component in point):
            return None
        for zone in self.zones:
            if zone.contains(*point):
                return zone
        return None

    def zone_for_event(self, event: Any) -> CameraZone | None:
        record = _event_dict(event)
        if record is None:
            return None
        point = _representative_position(record)
        return None if point is None else self.zone_for_point(*point)

    def analyze(self, events: Iterable[Any]) -> dict[str, Any]:
        aggregates: dict[str, dict[str, Any]] = {
            zone.zone_id: {
                "zone_id": zone.zone_id,
                "boundaries": zone.as_dict(),
                "event_count": 0,
                "high_risk_event_count": 0,
                "pedestrian_track_ids": set(),
                "vehicle_track_ids": set(),
                "events_by_vehicle_class": {},
                "durations": [],
                "time_to_conflict_values": [],
                "severity": "NONE",
            }
            for zone in self.zones
        }
        seen_event_ids: set[str] = set()
        for event in events:
            record = _event_dict(event)
            if record is None:
                continue
            event_id = record.get("event_id")
            if (
                not isinstance(event_id, str)
                or not event_id
                or event_id in seen_event_ids
                or not _valid_track_id(record.get("pedestrian_track_id"))
                or not _valid_track_id(record.get("vehicle_track_id"))
                or record.get("peak_risk_level") != "HIGH"
            ):
                continue
            seen_event_ids.add(event_id)
            zone = self.zone_for_event(record)
            if zone is None:
                continue
            aggregate = aggregates[zone.zone_id]
            aggregate["event_count"] += 1
            if record.get("peak_risk_level") == "HIGH":
                aggregate["high_risk_event_count"] += 1
            pedestrian_id = record.get("pedestrian_track_id")
            vehicle_id = record.get("vehicle_track_id")
            aggregate["pedestrian_track_ids"].add(pedestrian_id)
            aggregate["vehicle_track_ids"].add(vehicle_id)
            vehicle_class = record.get("vehicle_class", "unknown")
            if not isinstance(vehicle_class, str) or not vehicle_class:
                vehicle_class = "unknown"
            class_counts = aggregate["events_by_vehicle_class"]
            class_counts[vehicle_class] = class_counts.get(vehicle_class, 0) + 1
            duration = record.get("duration_seconds")
            if isinstance(duration, (int, float)) and not isinstance(duration, bool):
                if isfinite(float(duration)) and duration >= 0:
                    aggregate["durations"].append(float(duration))
            time_to_conflict = record.get("minimum_estimated_time_to_conflict")
            if isinstance(time_to_conflict, (int, float)) and not isinstance(time_to_conflict, bool):
                if isfinite(float(time_to_conflict)) and time_to_conflict >= 0:
                    aggregate["time_to_conflict_values"].append(float(time_to_conflict))

        zone_results: list[dict[str, Any]] = []
        for zone in self.zones:
            aggregate = aggregates[zone.zone_id]
            durations = aggregate.pop("durations")
            conflict_times = aggregate.pop("time_to_conflict_values")
            aggregate["pedestrian_track_count"] = len(aggregate.pop("pedestrian_track_ids"))
            aggregate["vehicle_track_count"] = len(aggregate.pop("vehicle_track_ids"))
            aggregate["average_event_duration_seconds"] = (
                sum(durations) / len(durations) if durations else None
            )
            aggregate["minimum_estimated_time_to_conflict"] = (
                min(conflict_times) if conflict_times else None
            )
            aggregate["severity"] = hotspot_severity(
                aggregate["event_count"], self.config
            )
            zone_results.append(aggregate)

        ranking = sorted(
            zone_results,
            key=lambda zone: (-zone["event_count"], zone["zone_id"]),
        )
        highest_count = ranking[0]["event_count"] if ranking else 0
        highest_risk_zones = (
            [zone["zone_id"] for zone in ranking if zone["event_count"] == highest_count]
            if highest_count > 0
            else []
        )
        return {
            "zones": zone_results,
            "ranking": ranking,
            "highest_risk_zones": highest_risk_zones,
            "total_events": sum(zone["event_count"] for zone in zone_results),
            "zones_without_events": [
                zone["zone_id"] for zone in zone_results if zone["event_count"] == 0
            ],
        }
