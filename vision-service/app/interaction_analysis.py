from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Any


@dataclass(frozen=True)
class RiskThresholds:
    prediction_horizon_seconds: float = 2.0
    conflict_distance_pixels: float = 80.0
    medium_time_to_conflict_seconds: float = 2.0
    high_time_to_conflict_seconds: float = 0.75

    def __post_init__(self) -> None:
        values = (
            self.prediction_horizon_seconds,
            self.conflict_distance_pixels,
            self.medium_time_to_conflict_seconds,
            self.high_time_to_conflict_seconds,
        )
        if not all(isfinite(float(value)) for value in values):
            raise ValueError("risk thresholds must be finite")
        if self.prediction_horizon_seconds <= 0:
            raise ValueError("prediction_horizon_seconds must be positive")
        if self.conflict_distance_pixels < 0:
            raise ValueError("conflict_distance_pixels must not be negative")
        if self.medium_time_to_conflict_seconds <= 0:
            raise ValueError("medium_time_to_conflict_seconds must be positive")
        if self.high_time_to_conflict_seconds <= 0:
            raise ValueError("high_time_to_conflict_seconds must be positive")
        if self.high_time_to_conflict_seconds > self.medium_time_to_conflict_seconds:
            raise ValueError("high time threshold must not exceed medium time threshold")


def _point(value: dict[str, Any] | None) -> tuple[float, float] | None:
    if not isinstance(value, dict):
        return None
    try:
        point = (float(value["x"]), float(value["y"]))
    except (KeyError, TypeError, ValueError):
        return None
    return point if all(isfinite(component) for component in point) else None


def _velocity(movement: dict[str, Any]) -> tuple[float, float] | None:
    try:
        horizontal = float(movement["horizontal_movement_pixels"])
        vertical = float(movement["vertical_movement_pixels"])
        elapsed = float(movement["elapsed_seconds"])
    except (KeyError, TypeError, ValueError):
        return None
    if elapsed <= 0 or not all(isfinite(value) for value in (horizontal, vertical, elapsed)):
        return None
    return horizontal / elapsed, vertical / elapsed


def _movement_record(
    movement: dict[str, Any],
    position: tuple[float, float],
) -> dict[str, Any]:
    velocity = _velocity(movement)
    return {
        "class_name": movement.get("class_name"),
        "track_id": movement.get("track_id"),
        "position": {"x": position[0], "y": position[1]},
        "velocity": None if velocity is None else {"x": velocity[0], "y": velocity[1]},
        "timestamp_seconds": movement.get("timestamp_seconds"),
    }


def _projected_separation(
    pedestrian_position: tuple[float, float],
    pedestrian_velocity: tuple[float, float],
    vehicle_position: tuple[float, float],
    vehicle_velocity: tuple[float, float],
    seconds: float,
) -> float:
    pedestrian = (
        pedestrian_position[0] + pedestrian_velocity[0] * seconds,
        pedestrian_position[1] + pedestrian_velocity[1] * seconds,
    )
    vehicle = (
        vehicle_position[0] + vehicle_velocity[0] * seconds,
        vehicle_position[1] + vehicle_velocity[1] * seconds,
    )
    return hypot(pedestrian[0] - vehicle[0], pedestrian[1] - vehicle[1])


def estimate_time_to_conflict(
    relative_position: tuple[float, float],
    relative_velocity: tuple[float, float],
    horizon_seconds: float,
    conflict_distance_pixels: float,
) -> float | None:
    """Estimate image-space time until projected separation enters the conflict radius."""
    values = (*relative_position, *relative_velocity, horizon_seconds, conflict_distance_pixels)
    if not all(isfinite(float(value)) for value in values):
        return None
    if horizon_seconds <= 0 or conflict_distance_pixels < 0:
        return None
    relative_speed_squared = relative_velocity[0] ** 2 + relative_velocity[1] ** 2
    if relative_speed_squared <= 0:
        return None
    current_distance = hypot(*relative_position)
    if current_distance <= conflict_distance_pixels:
        approaching = (
            relative_position[0] * relative_velocity[0]
            + relative_position[1] * relative_velocity[1]
        ) < 0
        return 0.0 if approaching else None
    dot_product = (
        relative_position[0] * relative_velocity[0]
        + relative_position[1] * relative_velocity[1]
    )
    if dot_product >= 0:
        return None
    discriminant = dot_product**2 - relative_speed_squared * (
        current_distance**2 - conflict_distance_pixels**2
    )
    if discriminant < 0:
        return None
    first_intersection = (-dot_product - discriminant**0.5) / relative_speed_squared
    return first_intersection if 0 <= first_intersection <= horizon_seconds else None


def _interaction_status(
    time_to_conflict: float | None,
    relative_position: tuple[float, float],
    relative_velocity: tuple[float, float],
    thresholds: RiskThresholds,
) -> tuple[str, bool, str]:
    if time_to_conflict is not None:
        if time_to_conflict <= thresholds.high_time_to_conflict_seconds:
            return "approaching", True, "HIGH"
        return "approaching", True, "MEDIUM"
    dot_product = (
        relative_position[0] * relative_velocity[0]
        + relative_position[1] * relative_velocity[1]
    )
    if dot_product > 0:
        return "moving_away", False, "LOW"
    if relative_velocity == (0.0, 0.0):
        return "maintaining_separation", False, "LOW"
    return "no_predicted_conflict", False, "LOW"


def analyze_pair(
    pedestrian: dict[str, Any],
    vehicle: dict[str, Any],
    thresholds: RiskThresholds | None = None,
) -> dict[str, Any]:
    """Analyze one current pedestrian/vehicle movement pair in image space."""
    config = thresholds or RiskThresholds()
    pedestrian_position = _point(pedestrian.get("current_center"))
    vehicle_position = _point(vehicle.get("current_center"))
    pedestrian_velocity = _velocity(pedestrian)
    vehicle_velocity = _velocity(vehicle)
    base = {
        "pedestrian_track_id": pedestrian.get("track_id"),
        "vehicle_track_id": vehicle.get("track_id"),
        "vehicle_class": vehicle.get("class_name"),
        "pedestrian_position": None if pedestrian_position is None else {"x": pedestrian_position[0], "y": pedestrian_position[1]},
        "vehicle_position": None if vehicle_position is None else {"x": vehicle_position[0], "y": vehicle_position[1]},
        "relative_position": None,
        "relative_velocity": None,
        "interaction_status": "invalid_data",
        "trajectory_conflict": False,
        "estimated_time_to_conflict": None,
        "risk_level": "LOW",
        "timestamp": pedestrian.get("timestamp_seconds"),
        "source": "video-derived-image-space",
    }
    if pedestrian_position is None or vehicle_position is None or pedestrian_velocity is None or vehicle_velocity is None:
        return base
    relative_position = (
        pedestrian_position[0] - vehicle_position[0],
        pedestrian_position[1] - vehicle_position[1],
    )
    relative_velocity = (
        pedestrian_velocity[0] - vehicle_velocity[0],
        pedestrian_velocity[1] - vehicle_velocity[1],
    )
    time_to_conflict = estimate_time_to_conflict(
        relative_position,
        relative_velocity,
        config.prediction_horizon_seconds,
        config.conflict_distance_pixels,
    )
    status, conflict, risk = _interaction_status(
        time_to_conflict, relative_position, relative_velocity, config
    )
    base.update(
        {
            "relative_position": {"x": relative_position[0], "y": relative_position[1]},
            "relative_velocity": {"x": relative_velocity[0], "y": relative_velocity[1]},
            "interaction_status": status,
            "trajectory_conflict": conflict,
            "estimated_time_to_conflict": time_to_conflict,
            "risk_level": risk,
        }
    )
    return base


def analyze_frame(
    movements: list[dict[str, Any]],
    thresholds: RiskThresholds | None = None,
) -> list[dict[str, Any]]:
    """Analyze every pedestrian–vehicle combination in one observed frame."""
    pedestrians = [item for item in movements if item.get("class_name") == "pedestrian"]
    vehicles = [
        item for item in movements
        if item.get("class_name") in {"car", "motorcycle", "bus", "truck"}
    ]
    return [
        analyze_pair(pedestrian, vehicle, thresholds)
        for pedestrian in pedestrians
        for vehicle in vehicles
    ]
