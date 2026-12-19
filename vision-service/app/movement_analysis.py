from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Any


@dataclass(frozen=True)
class Center:
    x: float
    y: float

    def as_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y}


def center_from_bbox(bounding_box: dict[str, Any]) -> Center:
    """Return the center of a valid x1/y1/x2/y2 bounding box."""
    try:
        x1 = float(bounding_box["x1"])
        y1 = float(bounding_box["y1"])
        x2 = float(bounding_box["x2"])
        y2 = float(bounding_box["y2"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("bounding box must contain numeric x1, y1, x2, and y2") from error
    if not all(isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("bounding box coordinates must be finite")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bounding box must have positive width and height")
    return Center((x1 + x2) / 2, (y1 + y2) / 2)


def movement_direction(horizontal: float, vertical: float, epsilon: float = 1e-9) -> str:
    """Return a screen-coordinate direction, where positive y means down."""
    horizontal_active = abs(horizontal) > epsilon
    vertical_active = abs(vertical) > epsilon
    if not horizontal_active and not vertical_active:
        return "stationary"
    horizontal_name = "right" if horizontal > 0 else "left"
    vertical_name = "down" if vertical > 0 else "up"
    if horizontal_active and vertical_active:
        return f"{vertical_name}-{horizontal_name}"
    return horizontal_name if horizontal_active else vertical_name


class TrajectoryAnalyzer:
    """Maintains independent pixel trajectories keyed by class and track ID."""

    def __init__(self, max_history_points: int = 30, smoothing_alpha: float | None = None) -> None:
        if max_history_points < 1:
            raise ValueError("max_history_points must be at least 1")
        if smoothing_alpha is not None and not 0 < smoothing_alpha <= 1:
            raise ValueError("smoothing_alpha must be greater than 0 and at most 1")
        self.max_history_points = max_history_points
        self.smoothing_alpha = smoothing_alpha
        self._last_observations: dict[tuple[str, int], tuple[int, float, Center]] = {}
        self._smoothed_velocities: dict[tuple[str, int], float] = {}
        self.history: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.trail_points: dict[tuple[str, int], list[Center]] = {}

    def update_frame(
        self,
        frame_index: int,
        detections: list[dict[str, Any]],
        fps: float,
    ) -> list[dict[str, Any]]:
        if fps <= 0 or not isfinite(float(fps)):
            raise ValueError("fps must be a positive finite number")
        timestamp = float(frame_index) / float(fps)
        movements = []
        for detection in detections:
            track_id = detection.get("track_id")
            class_name = detection.get("class_name")
            if track_id is None or not isinstance(class_name, str):
                continue
            try:
                center = center_from_bbox(detection["bounding_box"])
            except (KeyError, TypeError, ValueError):
                continue
            key = (class_name, int(track_id))
            previous = self._last_observations.get(key)
            if previous is None:
                movement = self._movement_record(
                    detection, frame_index, timestamp, center, None, None
                )
            else:
                previous_frame, previous_timestamp, previous_center = previous
                elapsed = timestamp - previous_timestamp
                if elapsed <= 0:
                    continue
                horizontal = center.x - previous_center.x
                vertical = center.y - previous_center.y
                movement = self._movement_record(
                    detection,
                    frame_index,
                    timestamp,
                    center,
                    previous_center,
                    {
                        "frame_index": previous_frame,
                        "timestamp_seconds": previous_timestamp,
                        "elapsed_seconds": elapsed,
                        "horizontal_movement_pixels": horizontal,
                        "vertical_movement_pixels": vertical,
                        "pixel_displacement": hypot(horizontal, vertical),
                        "direction": movement_direction(horizontal, vertical),
                        "velocity_pixels_per_second": hypot(horizontal, vertical) / elapsed,
                    },
                )
                raw_velocity = movement["velocity_pixels_per_second"]
                previous_smoothed = self._smoothed_velocities.get(key)
                if self.smoothing_alpha is None or previous_smoothed is None:
                    smoothed_velocity = raw_velocity
                else:
                    smoothed_velocity = (
                        self.smoothing_alpha * raw_velocity
                        + (1 - self.smoothing_alpha) * previous_smoothed
                    )
                self._smoothed_velocities[key] = smoothed_velocity
                movement["smoothed_velocity_pixels_per_second"] = smoothed_velocity
            self.trail_points.setdefault(key, []).append(center)
            self.trail_points[key] = self.trail_points[key][-self.max_history_points :]
            self._last_observations[key] = (frame_index, timestamp, center)
            self.history.setdefault(key, []).append(movement)
            movements.append(movement)
        return movements

    def get_trail(self, class_name: str, track_id: int) -> list[dict[str, float]]:
        return [point.as_dict() for point in self.trail_points.get((class_name, track_id), [])]

    @staticmethod
    def _movement_record(
        detection: dict[str, Any],
        frame_index: int,
        timestamp: float,
        center: Center,
        previous_center: Center | None,
        details: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return {
            "class_name": detection["class_name"],
            "track_id": int(detection["track_id"]),
            "frame_index": frame_index,
            "timestamp_seconds": timestamp,
            "previous_center": None if previous_center is None else previous_center.as_dict(),
            "current_center": center.as_dict(),
            "elapsed_seconds": None if details is None else details["elapsed_seconds"],
            "horizontal_movement_pixels": None if details is None else details["horizontal_movement_pixels"],
            "vertical_movement_pixels": None if details is None else details["vertical_movement_pixels"],
            "pixel_displacement": None if details is None else details["pixel_displacement"],
            "direction": None if details is None else details["direction"],
            "velocity_pixels_per_second": (
                None if details is None else details["velocity_pixels_per_second"]
            ),
            "smoothed_velocity_pixels_per_second": None,
        }
