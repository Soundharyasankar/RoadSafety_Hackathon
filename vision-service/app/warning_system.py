from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class WarningConfig:
    resolution_timeout_seconds: float = 0.5
    cooldown_seconds: float = 0.5

    def __post_init__(self) -> None:
        values = (self.resolution_timeout_seconds, self.cooldown_seconds)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            for value in values
        ):
            raise ValueError("warning configuration values must be finite numbers")
        if self.resolution_timeout_seconds < 0:
            raise ValueError("resolution_timeout_seconds must not be negative")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must not be negative")


@dataclass
class WarningAlert:
    alert_id: str
    pedestrian_track_id: int
    vehicle_track_id: int
    vehicle_class: str
    risk_level: str
    estimated_time_to_conflict: float | None
    interaction_status: str
    event_timestamp: float
    last_updated_timestamp: float
    alert_message: str
    status: str = "ACTIVE"
    peak_risk_level: str = "MEDIUM"
    resolved_timestamp: float | None = None
    pedestrian_position: dict[str, float] | None = None
    vehicle_position: dict[str, float] | None = None
    source: str = "video-derived-image-space"

    def as_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "pedestrian_track_id": self.pedestrian_track_id,
            "vehicle_track_id": self.vehicle_track_id,
            "vehicle_class": self.vehicle_class,
            "risk_level": self.risk_level,
            "peak_risk_level": self.peak_risk_level,
            "estimated_time_to_conflict": self.estimated_time_to_conflict,
            "interaction_status": self.interaction_status,
            "event_timestamp": self.event_timestamp,
            "timestamp": self.event_timestamp,
            "last_updated_timestamp": self.last_updated_timestamp,
            "resolved_timestamp": self.resolved_timestamp,
            "alert_message": self.alert_message,
            "status": self.status,
            "pedestrian_position": (
                None
                if self.pedestrian_position is None
                else dict(self.pedestrian_position)
            ),
            "vehicle_position": (
                None if self.vehicle_position is None else dict(self.vehicle_position)
            ),
            "source": self.source,
        }


@dataclass(frozen=True)
class WarningUpdate:
    action: str
    alert: WarningAlert | None
    resolved_alerts: tuple[WarningAlert, ...] = ()


class WarningManager:
    """Converts existing Stage 3 risk records into in-memory alerts."""

    _RISK_LEVELS = {"MEDIUM", "HIGH"}

    def __init__(self, config: WarningConfig | None = None) -> None:
        self.config = config or WarningConfig()
        self._active_alerts: dict[tuple[int, int], WarningAlert] = {}
        self._resolved_alerts: list[WarningAlert] = []
        self._alert_sequences: dict[tuple[int, int], int] = {}
        self._last_accepted_timestamps: dict[tuple[int, int], float] = {}
        self._last_resolved_timestamps: dict[tuple[int, int], float] = {}
        self._latest_timestamp: float | None = None

    @staticmethod
    def _track_id(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if isinstance(value, float) and (
            not isfinite(value) or not value.is_integer()
        ):
            return None
        track_id = int(value)
        return track_id if track_id >= 0 else None

    @staticmethod
    def _timestamp(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        timestamp = float(value)
        return timestamp if isfinite(timestamp) and timestamp >= 0 else None

    @staticmethod
    def _optional_time(value: Any) -> float | None | object:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return _INVALID
        result = float(value)
        if not isfinite(result) or result < 0:
            return _INVALID
        return result

    @staticmethod
    def _point(value: Any) -> dict[str, float] | None:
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
        if not all(isfinite(component) for component in point):
            return None
        return {"x": point[0], "y": point[1]}

    def _fields(
        self, interaction: dict[str, Any]
    ) -> tuple[
        tuple[int, int],
        float,
        str,
        str,
        float | None,
        str,
        dict[str, float] | None,
        dict[str, float] | None,
    ] | None:
        if not isinstance(interaction, dict):
            return None
        risk_level = interaction.get("risk_level")
        if risk_level not in self._RISK_LEVELS:
            return None
        pedestrian_id = self._track_id(interaction.get("pedestrian_track_id"))
        vehicle_id = self._track_id(interaction.get("vehicle_track_id"))
        timestamp = self._timestamp(interaction.get("timestamp"))
        estimated_time = self._optional_time(
            interaction.get("estimated_time_to_conflict")
        )
        if (
            pedestrian_id is None
            or vehicle_id is None
            or timestamp is None
            or estimated_time is _INVALID
        ):
            return None
        vehicle_class = interaction.get("vehicle_class", "unknown")
        if not isinstance(vehicle_class, str) or not vehicle_class.strip():
            vehicle_class = "unknown"
        interaction_status = interaction.get("interaction_status", "unknown")
        if not isinstance(interaction_status, str) or not interaction_status:
            interaction_status = "unknown"
        return (
            (pedestrian_id, vehicle_id),
            timestamp,
            vehicle_class,
            risk_level,
            estimated_time,
            interaction_status,
            self._point(interaction.get("pedestrian_position")),
            self._point(interaction.get("vehicle_position")),
        )

    @staticmethod
    def _message(
        risk_level: str,
        pedestrian_id: int,
        vehicle_id: int,
        vehicle_class: str,
        estimated_time: float | None,
    ) -> str:
        prefix = "CRITICAL" if risk_level == "HIGH" else "CAUTION"
        description = (
            f"{prefix}: {'High-risk interaction' if risk_level == 'HIGH' else 'Potential interaction'} "
            f"detected between pedestrian P{pedestrian_id} and "
            f"{vehicle_class} V{vehicle_id}."
        )
        if estimated_time is not None:
            description += (
                f" Estimated image-space time-to-conflict: "
                f"{estimated_time:.3f}s; this is not real-world TTC."
            )
        return description

    def _next_alert_id(self, pair: tuple[int, int]) -> str:
        sequence = self._alert_sequences.get(pair, 0) + 1
        self._alert_sequences[pair] = sequence
        return f"alert-{pair[0]}-{pair[1]}-{sequence}"

    def _resolve_pair(
        self, pair: tuple[int, int], timestamp: float
    ) -> WarningAlert | None:
        alert = self._active_alerts.pop(pair, None)
        if alert is None:
            return None
        alert.status = "RESOLVED"
        alert.resolved_timestamp = timestamp
        self._last_resolved_timestamps[pair] = timestamp
        self._resolved_alerts.append(alert)
        return alert

    def advance_time(self, timestamp: Any) -> tuple[WarningAlert, ...]:
        """Resolve alerts whose last qualifying observation exceeded the timeout."""
        current = self._timestamp(timestamp)
        if current is None:
            return ()
        if self._latest_timestamp is not None and current < self._latest_timestamp:
            return ()
        self._latest_timestamp = current
        resolved: list[WarningAlert] = []
        for pair, alert in list(self._active_alerts.items()):
            if (
                current - alert.last_updated_timestamp
                >= self.config.resolution_timeout_seconds
            ):
                closed = self._resolve_pair(pair, current)
                if closed is not None:
                    resolved.append(closed)
        return tuple(resolved)

    def process_interaction(self, interaction: dict[str, Any]) -> WarningUpdate:
        fields = self._fields(interaction)
        if fields is None:
            return WarningUpdate("ignored", None)
        (
            pair,
            timestamp,
            vehicle_class,
            risk_level,
            estimated_time,
            interaction_status,
            pedestrian_position,
            vehicle_position,
        ) = fields
        last_timestamp = self._last_accepted_timestamps.get(pair)
        if last_timestamp is not None and timestamp <= last_timestamp:
            return WarningUpdate("ignored", self._active_alerts.get(pair))
        last_resolved = self._last_resolved_timestamps.get(pair)
        if last_resolved is not None and timestamp < last_resolved:
            return WarningUpdate("ignored", None)

        resolved_alerts = (
            list(self.advance_time(timestamp))
            if self._latest_timestamp is None or timestamp >= self._latest_timestamp
            else []
        )
        active = self._active_alerts.get(pair)
        if active is None:
            if (
                last_resolved is not None
                and timestamp - last_resolved < self.config.cooldown_seconds
            ):
                return WarningUpdate("suppressed", None, tuple(resolved_alerts))
            alert = WarningAlert(
                alert_id=self._next_alert_id(pair),
                pedestrian_track_id=pair[0],
                vehicle_track_id=pair[1],
                vehicle_class=vehicle_class,
                risk_level=risk_level,
                peak_risk_level=risk_level,
                estimated_time_to_conflict=estimated_time,
                interaction_status=interaction_status,
                event_timestamp=timestamp,
                last_updated_timestamp=timestamp,
                alert_message=self._message(
                    risk_level, pair[0], pair[1], vehicle_class, estimated_time
                ),
                pedestrian_position=pedestrian_position,
                vehicle_position=vehicle_position,
            )
            self._active_alerts[pair] = alert
            self._last_accepted_timestamps[pair] = timestamp
            return WarningUpdate("created", alert, tuple(resolved_alerts))

        active.status = "UPDATED"
        active.risk_level = risk_level
        if risk_level == "HIGH":
            active.peak_risk_level = "HIGH"
        active.vehicle_class = vehicle_class
        active.estimated_time_to_conflict = estimated_time
        active.interaction_status = interaction_status
        active.last_updated_timestamp = timestamp
        active.alert_message = self._message(
            risk_level, pair[0], pair[1], vehicle_class, estimated_time
        )
        if pedestrian_position is not None:
            active.pedestrian_position = pedestrian_position
        if vehicle_position is not None:
            active.vehicle_position = vehicle_position
        self._last_accepted_timestamps[pair] = timestamp
        return WarningUpdate("updated", active, tuple(resolved_alerts))

    process_observation = process_interaction

    def finalize(self, timestamp: Any = None) -> tuple[WarningAlert, ...]:
        current = self._timestamp(timestamp)
        if current is None:
            current = self._latest_timestamp
        if current is None:
            return ()
        return tuple(
            alert
            for pair in list(self._active_alerts)
            if (alert := self._resolve_pair(pair, current)) is not None
        )

    def get_active_alerts(self) -> list[WarningAlert]:
        return list(self._active_alerts.values())

    def get_resolved_alerts(self) -> list[WarningAlert]:
        return list(self._resolved_alerts)

    def summary(self) -> dict[str, Any]:
        all_alerts = self.get_resolved_alerts() + self.get_active_alerts()
        return {
            "total_alerts": len(all_alerts),
            "active_alerts": len(self._active_alerts),
            "resolved_alerts": len(self._resolved_alerts),
            "alerts_by_risk_level": {
                level: sum(1 for alert in all_alerts if alert.risk_level == level)
                for level in ("MEDIUM", "HIGH")
            },
            "alerts_by_status": {
                status: sum(1 for alert in all_alerts if alert.status == status)
                for status in ("ACTIVE", "UPDATED", "RESOLVED")
            },
            "alerts": [alert.as_dict() for alert in all_alerts],
        }


_INVALID = object()
