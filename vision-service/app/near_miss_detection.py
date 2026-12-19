from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class NearMissConfig:
    """Configuration for grouping image-space near-miss candidates."""

    event_gap_tolerance_seconds: float = 0.5

    def __post_init__(self) -> None:
        if not isfinite(float(self.event_gap_tolerance_seconds)):
            raise ValueError("event_gap_tolerance_seconds must be finite")
        if self.event_gap_tolerance_seconds < 0:
            raise ValueError("event_gap_tolerance_seconds must not be negative")


@dataclass
class NearMissEvent:
    event_id: str
    pedestrian_track_id: int
    vehicle_track_id: int
    vehicle_class: str
    start_timestamp: float
    last_observed_timestamp: float
    end_timestamp: float | None = None
    observation_count: int = 0
    event_status: str = "ACTIVE"
    peak_risk_level: str = "HIGH"
    minimum_estimated_time_to_conflict: float | None = None
    peak_interaction_status: str | None = None
    interaction_status_history: list[str] = field(default_factory=list)
    source: str = "video-derived-image-space"
    representative_position: dict[str, float] | None = None

    @property
    def duration_seconds(self) -> float:
        end = self.end_timestamp
        if end is None:
            end = self.last_observed_timestamp
        return max(0.0, end - self.start_timestamp)

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "pedestrian_track_id": self.pedestrian_track_id,
            "vehicle_track_id": self.vehicle_track_id,
            "vehicle_class": self.vehicle_class,
            "start_timestamp": self.start_timestamp,
            "last_observed_timestamp": self.last_observed_timestamp,
            "end_timestamp": self.end_timestamp,
            "duration_seconds": self.duration_seconds,
            "observation_count": self.observation_count,
            "event_status": self.event_status,
            "peak_risk_level": self.peak_risk_level,
            "minimum_estimated_time_to_conflict": (
                self.minimum_estimated_time_to_conflict
            ),
            "peak_interaction_status": self.peak_interaction_status,
            "interaction_status_history": list(self.interaction_status_history),
            "source": self.source,
            "representative_position": (
                None
                if self.representative_position is None
                else dict(self.representative_position)
            ),
        }


@dataclass(frozen=True)
class EventUpdate:
    action: str
    event: NearMissEvent | None
    closed_events: tuple[NearMissEvent, ...] = ()


class NearMissEventDetector:
    """Groups eligible Stage 3 observations into in-memory candidate events."""

    def __init__(self, config: NearMissConfig | None = None) -> None:
        self.config = config or NearMissConfig()
        self._active_events: dict[tuple[int, int], NearMissEvent] = {}
        self._completed_events: list[NearMissEvent] = []
        self._event_sequences: dict[tuple[int, int], int] = {}
        self._last_accepted_timestamps: dict[tuple[int, int], float] = {}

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
    def _coordinate(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        coordinate = float(value)
        return coordinate if isfinite(coordinate) else None

    @classmethod
    def _candidate_fields(
        cls, interaction: dict[str, Any]
    ) -> tuple[
        tuple[int, int], float, str, float, str, dict[str, float] | None
    ] | None:
        if not isinstance(interaction, dict):
            return None
        if interaction.get("risk_level") != "HIGH":
            return None
        if interaction.get("trajectory_conflict") is not True:
            return None
        pedestrian_id = cls._track_id(interaction.get("pedestrian_track_id"))
        vehicle_id = cls._track_id(interaction.get("vehicle_track_id"))
        timestamp = cls._timestamp(interaction.get("timestamp"))
        time_to_conflict = cls._coordinate(
            interaction.get("estimated_time_to_conflict")
        )
        if (
            pedestrian_id is None
            or vehicle_id is None
            or timestamp is None
            or time_to_conflict is None
            or time_to_conflict < 0
        ):
            return None
        vehicle_class = interaction.get("vehicle_class", "unknown")
        if not isinstance(vehicle_class, str) or not vehicle_class.strip():
            vehicle_class = "unknown"
        status = interaction.get("interaction_status")
        if not isinstance(status, str) or not status:
            status = "unknown"
        position = cls._representative_position(interaction)
        return (
            (pedestrian_id, vehicle_id),
            timestamp,
            vehicle_class,
            time_to_conflict,
            status,
            position,
        )

    @staticmethod
    def _representative_position(
        interaction: dict[str, Any],
    ) -> dict[str, float] | None:
        for key in ("conflict_position", "representative_position", "position"):
            value = interaction.get(key)
            if isinstance(value, dict):
                x = NearMissEventDetector._coordinate(value.get("x"))
                y = NearMissEventDetector._coordinate(value.get("y"))
                if x is not None and y is not None:
                    point = x, y
                    return {"x": point[0], "y": point[1]}
        pedestrian = interaction.get("pedestrian_position")
        vehicle = interaction.get("vehicle_position")
        if isinstance(pedestrian, dict) and isinstance(vehicle, dict):
            pedestrian_x = NearMissEventDetector._coordinate(pedestrian.get("x"))
            pedestrian_y = NearMissEventDetector._coordinate(pedestrian.get("y"))
            vehicle_x = NearMissEventDetector._coordinate(vehicle.get("x"))
            vehicle_y = NearMissEventDetector._coordinate(vehicle.get("y"))
            if None in (pedestrian_x, pedestrian_y, vehicle_x, vehicle_y):
                return None
            return {
                "x": (pedestrian_x + vehicle_x) / 2,
                "y": (pedestrian_y + vehicle_y) / 2,
            }
        return None

    def _next_event_id(self, pair: tuple[int, int]) -> str:
        sequence = self._event_sequences.get(pair, 0) + 1
        self._event_sequences[pair] = sequence
        return f"near-miss-{pair[0]}-{pair[1]}-{sequence}"

    def _close_event(self, pair: tuple[int, int]) -> NearMissEvent:
        event = self._active_events.pop(pair)
        event.end_timestamp = event.last_observed_timestamp
        event.event_status = "CLOSED"
        self._completed_events.append(event)
        return event

    def process_interaction(self, interaction: dict[str, Any]) -> EventUpdate:
        """Process one Stage 3 result and return the lifecycle transition."""
        fields = self._candidate_fields(interaction)
        if fields is None:
            return EventUpdate("ignored", None)

        pair, timestamp, vehicle_class, time_to_conflict, status, position = fields
        active = self._active_events.get(pair)
        last_accepted_timestamp = self._last_accepted_timestamps.get(pair)
        if (
            last_accepted_timestamp is not None
            and timestamp <= last_accepted_timestamp
        ):
            return EventUpdate("ignored", active)
        closed_events: list[NearMissEvent] = []
        if active is not None:
            gap = timestamp - active.last_observed_timestamp
            if gap > self.config.event_gap_tolerance_seconds:
                closed_events.append(self._close_event(pair))
                active = None

        if active is None:
            event = NearMissEvent(
                event_id=self._next_event_id(pair),
                pedestrian_track_id=pair[0],
                vehicle_track_id=pair[1],
                vehicle_class=vehicle_class,
                start_timestamp=timestamp,
                last_observed_timestamp=timestamp,
                observation_count=1,
                minimum_estimated_time_to_conflict=time_to_conflict,
                peak_interaction_status=status,
                interaction_status_history=[status],
                representative_position=position,
            )
            self._active_events[pair] = event
            self._last_accepted_timestamps[pair] = timestamp
            return EventUpdate("created", event, tuple(closed_events))

        active.last_observed_timestamp = timestamp
        self._last_accepted_timestamps[pair] = timestamp
        if active.representative_position is None and position is not None:
            active.representative_position = position
        active.observation_count += 1
        previous_minimum = active.minimum_estimated_time_to_conflict
        active.minimum_estimated_time_to_conflict = (
            time_to_conflict
            if previous_minimum is None
            else min(previous_minimum, time_to_conflict)
        )
        active.peak_interaction_status = (
            status
            if active.minimum_estimated_time_to_conflict == time_to_conflict
            else active.peak_interaction_status
        )
        active.interaction_status_history.append(status)
        return EventUpdate("updated", active, tuple(closed_events))

    process_observation = process_interaction

    def get_active_events(self) -> list[NearMissEvent]:
        return list(self._active_events.values())

    def get_completed_events(self) -> list[NearMissEvent]:
        return list(self._completed_events)

    def finalize(self) -> list[NearMissEvent]:
        """Close all active events at their last observed timestamps."""
        finalized: list[NearMissEvent] = []
        for pair in list(self._active_events):
            finalized.append(self._close_event(pair))
        return finalized

    def summary(self) -> dict[str, Any]:
        all_events = self.get_completed_events() + self.get_active_events()
        by_vehicle_class: dict[str, int] = {}
        by_risk_level: dict[str, int] = {}
        for event in all_events:
            by_vehicle_class[event.vehicle_class] = by_vehicle_class.get(
                event.vehicle_class, 0
            ) + 1
            by_risk_level[event.peak_risk_level] = by_risk_level.get(
                event.peak_risk_level, 0
            ) + 1
        return {
            "total_events": len(all_events),
            "active_events": len(self._active_events),
            "closed_events": len(self._completed_events),
            "events_by_vehicle_class": by_vehicle_class,
            "events_by_risk_level": by_risk_level,
            "event_durations_seconds": [event.duration_seconds for event in all_events],
            "events": [event.as_dict() for event in all_events],
        }
