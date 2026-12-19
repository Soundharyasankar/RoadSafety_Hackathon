from app.interaction_analysis import (
    RiskThresholds,
    analyze_frame,
    analyze_pair,
    estimate_time_to_conflict,
)


def movement(class_name, track_id, x, y, vx, vy, timestamp=1.0, elapsed=1.0):
    return {
        "class_name": class_name,
        "track_id": track_id,
        "current_center": {"x": x, "y": y},
        "horizontal_movement_pixels": vx * elapsed,
        "vertical_movement_pixels": vy * elapsed,
        "elapsed_seconds": elapsed,
        "timestamp_seconds": timestamp,
    }


def test_objects_moving_toward_each_other_have_predicted_conflict():
    result = analyze_pair(
        movement("pedestrian", 1, 100, 0, -20, 0),
        movement("car", 8, 0, 0, 20, 0),
        RiskThresholds(conflict_distance_pixels=10, prediction_horizon_seconds=5),
    )
    assert result["interaction_status"] == "approaching"
    assert result["trajectory_conflict"] is True
    assert result["estimated_time_to_conflict"] == 2.25


def test_objects_moving_away_have_no_conflict():
    result = analyze_pair(
        movement("pedestrian", 1, 100, 0, 20, 0),
        movement("car", 8, 0, 0, 0, 0),
    )
    assert result["interaction_status"] == "moving_away"
    assert result["risk_level"] == "LOW"
    assert result["estimated_time_to_conflict"] is None


def test_parallel_motion_does_not_create_high_risk():
    result = analyze_pair(
        movement("pedestrian", 1, 100, 100, 10, 0),
        movement("car", 8, 0, 0, 10, 0),
        RiskThresholds(conflict_distance_pixels=20),
    )
    assert result["risk_level"] == "LOW"
    assert result["trajectory_conflict"] is False


def test_intersecting_paths_can_be_medium_or_high():
    result = analyze_pair(
        movement("pedestrian", 1, 100, 0, -10, 0),
        movement("car", 8, 0, 100, 0, -10),
        RiskThresholds(conflict_distance_pixels=15, prediction_horizon_seconds=20),
    )
    assert result["trajectory_conflict"] is True
    assert result["risk_level"] in {"MEDIUM", "HIGH"}


def test_non_intersecting_paths_have_no_conflict():
    result = analyze_pair(
        movement("pedestrian", 1, 100, 0, -10, 0),
        movement("car", 8, 0, 100, 0, 0),
        RiskThresholds(conflict_distance_pixels=5, prediction_horizon_seconds=5),
    )
    assert result["trajectory_conflict"] is False


def test_short_and_long_time_thresholds_are_configurable():
    short = analyze_pair(
        movement("pedestrian", 1, 20, 0, -10, 0),
        movement("car", 8, 0, 0, 0, 0),
        RiskThresholds(conflict_distance_pixels=5, high_time_to_conflict_seconds=1),
    )
    long = analyze_pair(
        movement("pedestrian", 1, 20, 0, -10, 0),
        movement("car", 8, 0, 0, 0, 0),
        RiskThresholds(conflict_distance_pixels=5, prediction_horizon_seconds=3),
    )
    assert short["estimated_time_to_conflict"] == 1.5
    assert short["risk_level"] == "MEDIUM"
    assert long["estimated_time_to_conflict"] == 1.5


def test_multiple_pairs_only_cross_class_are_created():
    results = analyze_frame(
        [
            movement("pedestrian", 1, 20, 0, -1, 0),
            movement("pedestrian", 2, 40, 0, -1, 0),
            movement("car", 8, 0, 0, 0, 0),
            movement("truck", 9, 0, 20, 0, 0),
        ]
    )
    assert {(item["pedestrian_track_id"], item["vehicle_track_id"]) for item in results} == {
        (1, 8), (1, 9), (2, 8), (2, 9)
    }


def test_missing_or_invalid_trajectory_data_is_safe():
    result = analyze_pair(
        {"class_name": "pedestrian", "track_id": 1, "current_center": None},
        movement("car", 8, 0, 0, 0, 0),
    )
    assert result["interaction_status"] == "invalid_data"
    assert result["risk_level"] == "LOW"


def test_zero_relative_velocity_does_not_divide_by_zero():
    result = analyze_pair(
        movement("pedestrian", 1, 20, 0, 5, 0),
        movement("car", 8, 0, 0, 5, 0),
    )
    assert result["relative_velocity"] == {"x": 0.0, "y": 0.0}
    assert result["estimated_time_to_conflict"] is None


def test_proximity_alone_does_not_create_high_risk():
    result = analyze_pair(
        movement("pedestrian", 1, 5, 0, 0, 0),
        movement("car", 8, 0, 0, 0, 0),
        RiskThresholds(conflict_distance_pixels=10),
    )
    assert result["trajectory_conflict"] is False
    assert result["risk_level"] == "LOW"


def test_pair_already_inside_radius_is_not_high_without_approach():
    result = analyze_pair(
        movement("pedestrian", 1, 5, 0, 0, 0),
        movement("car", 8, 0, 0, 0, 0),
        RiskThresholds(conflict_distance_pixels=10),
    )
    assert result["estimated_time_to_conflict"] is None
    assert result["trajectory_conflict"] is False
    assert result["risk_level"] == "LOW"


def test_pair_on_radius_boundary_enters_at_zero_when_approaching():
    result = analyze_pair(
        movement("pedestrian", 1, 10, 0, -20, 0),
        movement("car", 8, 0, 0, 0, 0),
        RiskThresholds(conflict_distance_pixels=10),
    )
    assert result["estimated_time_to_conflict"] == 0.0
    assert result["trajectory_conflict"] is True
    assert result["risk_level"] == "HIGH"


def test_pair_moving_away_from_boundary_has_no_future_conflict():
    result = analyze_pair(
        movement("pedestrian", 1, 10, 0, 20, 0),
        movement("car", 8, 0, 0, 0, 0),
        RiskThresholds(conflict_distance_pixels=10),
    )
    assert result["estimated_time_to_conflict"] is None
    assert result["interaction_status"] == "moving_away"
    assert result["risk_level"] == "LOW"


def test_conflict_time_is_earliest_entry_when_path_enters_and_exits():
    assert estimate_time_to_conflict((100, 0), (-40, 0), 5, 10) == 2.25


def test_conflict_at_horizon_boundary_is_included():
    assert estimate_time_to_conflict((20, 0), (-5, 0), 2, 10) == 2.0


def test_high_threshold_boundary_is_high():
    result = analyze_pair(
        movement("pedestrian", 1, 25, 0, -20, 0),
        movement("car", 8, 0, 0, 0, 0),
        RiskThresholds(conflict_distance_pixels=10, prediction_horizon_seconds=2),
    )
    assert result["estimated_time_to_conflict"] == 0.75
    assert result["risk_level"] == "HIGH"


def test_medium_threshold_boundary_is_medium():
    result = analyze_pair(
        movement("pedestrian", 1, 50, 0, -20, 0),
        movement("car", 8, 0, 0, 0, 0),
        RiskThresholds(conflict_distance_pixels=10, prediction_horizon_seconds=2),
    )
    assert result["estimated_time_to_conflict"] == 2.0
    assert result["risk_level"] == "MEDIUM"


def test_non_finite_inputs_are_rejected_safely():
    assert estimate_time_to_conflict((float("nan"), 0), (-1, 0), 2, 10) is None
    assert estimate_time_to_conflict((20, 0), (-1, 0), float("inf"), 10) is None
    for kwargs in (
        {"prediction_horizon_seconds": float("nan")},
        {"conflict_distance_pixels": float("inf")},
    ):
        try:
            RiskThresholds(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("non-finite risk thresholds must be rejected")
