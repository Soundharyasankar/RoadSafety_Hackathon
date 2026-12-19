import pytest

from app.movement_analysis import TrajectoryAnalyzer, center_from_bbox, movement_direction


def detection(track_id, class_name="pedestrian", x1=0, y1=0, x2=10, y2=10):
    return {
        "track_id": track_id,
        "class_name": class_name,
        "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def test_center_coordinate_calculation():
    assert center_from_bbox({"x1": 2, "y1": 4, "x2": 10, "y2": 14}).as_dict() == {"x": 6.0, "y": 9.0}


def test_stationary_object_has_zero_motion():
    analyzer = TrajectoryAnalyzer()
    analyzer.update_frame(0, [detection(1)], fps=10)
    result = analyzer.update_frame(1, [detection(1)], fps=10)[0]
    assert result["direction"] == "stationary"
    assert result["pixel_displacement"] == 0
    assert result["velocity_pixels_per_second"] == 0


@pytest.mark.parametrize(
    ("bbox", "direction"),
    [
        ({"x1": 10, "y1": 0, "x2": 20, "y2": 10}, "right"),
        ({"x1": 0, "y1": 10, "x2": 10, "y2": 20}, "down"),
    ],
)
def test_direction_calculation(bbox, direction):
    analyzer = TrajectoryAnalyzer()
    analyzer.update_frame(0, [detection(1)], fps=10)
    result = analyzer.update_frame(1, [detection(1, x1=bbox["x1"], y1=bbox["y1"], x2=bbox["x2"], y2=bbox["y2"])], fps=10)[0]
    assert result["direction"] == direction


def test_velocity_uses_elapsed_frame_gap():
    analyzer = TrajectoryAnalyzer()
    analyzer.update_frame(0, [detection(1)], fps=10)
    result = analyzer.update_frame(5, [detection(1, x1=50, x2=60)], fps=10)[0]
    assert result["elapsed_seconds"] == 0.5
    assert result["horizontal_movement_pixels"] == 50
    assert result["velocity_pixels_per_second"] == 100


def test_missing_frame_gap_is_preserved_and_history_is_per_track():
    analyzer = TrajectoryAnalyzer()
    analyzer.update_frame(0, [detection(1), detection(2, "car")], fps=20)
    analyzer.update_frame(1, [detection(2, "car", x1=10, x2=20)], fps=20)
    result = analyzer.update_frame(3, [detection(1, x1=20, x2=30), detection(2, "car", x1=30, x2=40)], fps=20)
    assert result[0]["track_id"] == 1
    assert result[0]["elapsed_seconds"] == 0.15
    assert result[1]["track_id"] == 2
    assert set(analyzer.history) == {("pedestrian", 1), ("car", 2)}


def test_invalid_detection_is_ignored():
    analyzer = TrajectoryAnalyzer()
    result = analyzer.update_frame(
        0,
        [detection(1, x1=10, x2=10), detection(None)],
        fps=30,
    )
    assert result == []
    assert analyzer.history == {}


def test_trail_is_bounded_and_keeps_separate_class_histories():
    analyzer = TrajectoryAnalyzer(max_history_points=2)
    analyzer.update_frame(0, [detection(1), detection(1, "car")], fps=10)
    analyzer.update_frame(1, [detection(1, x1=10, x2=20), detection(1, "car", x1=20, x2=30)], fps=10)
    analyzer.update_frame(2, [detection(1, x1=20, x2=30), detection(1, "car", x1=40, x2=50)], fps=10)
    assert len(analyzer.get_trail("pedestrian", 1)) == 2
    assert len(analyzer.get_trail("car", 1)) == 2
    assert analyzer.get_trail("pedestrian", 1)[0] == {"x": 15.0, "y": 5.0}


def test_ema_smoothing_preserves_raw_velocity():
    analyzer = TrajectoryAnalyzer(smoothing_alpha=0.5)
    analyzer.update_frame(0, [detection(1)], fps=10)
    first = analyzer.update_frame(1, [detection(1, x1=10, x2=20)], fps=10)[0]
    second = analyzer.update_frame(2, [detection(1, x1=40, x2=50)], fps=10)[0]
    assert first["velocity_pixels_per_second"] == 100
    assert second["velocity_pixels_per_second"] == 300
    assert second["smoothed_velocity_pixels_per_second"] == 200


def test_invalid_smoothing_configuration_is_rejected():
    with pytest.raises(ValueError):
        TrajectoryAnalyzer(smoothing_alpha=0)
