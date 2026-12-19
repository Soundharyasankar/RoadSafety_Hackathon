import pytest

from app.hotspot_analytics import HotspotAnalyzer, HotspotConfig, create_camera_zones
from app.near_miss_detection import NearMissEventDetector


def event(
    event_id,
    x,
    y,
    pedestrian_id=1,
    vehicle_id=8,
    vehicle_class="car",
    duration=1.0,
    time_to_conflict=0.4,
):
    return {
        "event_id": event_id,
        "pedestrian_track_id": pedestrian_id,
        "vehicle_track_id": vehicle_id,
        "vehicle_class": vehicle_class,
        "representative_position": {"x": x, "y": y},
        "duration_seconds": duration,
        "minimum_estimated_time_to_conflict": time_to_conflict,
        "peak_risk_level": "HIGH",
    }


def test_default_grid_has_nine_stable_zones():
    zones = create_camera_zones(900, 600)
    assert len(zones) == 9
    assert [zone.zone_id for zone in zones] == [f"zone-{i}" for i in range(1, 10)]


def test_custom_grid_dimensions():
    zones = create_camera_zones(100, 80, HotspotConfig(rows=2, columns=4))
    assert len(zones) == 8
    assert zones[-1].zone_id == "zone-8"


@pytest.mark.parametrize("dimensions", [(600, 1200), (1200, 600)])
def test_portrait_and_landscape_dimensions_are_supported(dimensions):
    zones = create_camera_zones(*dimensions)
    assert zones[0].x1 == 0
    assert zones[0].y1 == 0
    assert zones[-1].x2 == dimensions[0]
    assert zones[-1].y2 == dimensions[1]


def test_non_even_dimensions_cover_complete_frame_without_overlap():
    zones = create_camera_zones(10, 8, HotspotConfig(rows=3, columns=3))
    assert sum((zone.x2 - zone.x1) * (zone.y2 - zone.y1) for zone in zones) == 80
    for first in zones:
        for second in zones:
            if first.zone_id == second.zone_id:
                continue
            overlap_width = max(0, min(first.x2, second.x2) - max(first.x1, second.x1))
            overlap_height = max(0, min(first.y2, second.y2) - max(first.y1, second.y1))
            assert overlap_width * overlap_height == 0


def test_point_to_zone_assignment_and_boundaries_are_deterministic():
    analyzer = HotspotAnalyzer(10, 8)
    assert analyzer.zone_for_point(0, 0).zone_id == "zone-1"
    assert analyzer.zone_for_point(3, 0).zone_id == "zone-2"
    assert analyzer.zone_for_point(10, 8).zone_id == "zone-9"
    assert analyzer.zone_for_point(-1, 0) is None
    assert analyzer.zone_for_point(10.1, 0) is None


def test_out_of_frame_event_position_is_not_assigned():
    analyzer = HotspotAnalyzer(90, 90)
    record = event("event-1", 10, 10)
    record["representative_position"] = {"x": 90.1, "y": 10}
    assert analyzer.analyze([record])["total_events"] == 0


@pytest.mark.parametrize("position", [None, {"x": float("nan"), "y": 2}, {"x": 2}])
def test_invalid_or_missing_event_location_is_not_assigned(position):
    analyzer = HotspotAnalyzer(90, 90)
    record = event("event-1", 10, 10)
    record["representative_position"] = position
    summary = analyzer.analyze([record])
    assert summary["total_events"] == 0
    assert summary["zones_without_events"] == [f"zone-{i}" for i in range(1, 10)]


def test_each_event_is_counted_once_and_empty_zones_are_returned():
    analyzer = HotspotAnalyzer(90, 90)
    record = event("event-1", 10, 10)
    summary = analyzer.analyze([record, dict(record)])
    assert summary["total_events"] == 1
    assert summary["zones"][0]["event_count"] == 1
    assert len(summary["zones"]) == 9
    assert len(summary["zones_without_events"]) == 8


def test_stage_four_event_stores_midpoint_representative_position():
    detector = NearMissEventDetector()
    update = detector.process_interaction(
        {
            "pedestrian_track_id": 1,
            "vehicle_track_id": 8,
            "vehicle_class": "car",
            "timestamp": 1.0,
            "risk_level": "HIGH",
            "trajectory_conflict": True,
            "estimated_time_to_conflict": 0.4,
            "interaction_status": "approaching",
            "pedestrian_position": {"x": 10, "y": 10},
            "vehicle_position": {"x": 20, "y": 20},
        }
    )
    analyzer = HotspotAnalyzer(90, 90)
    assert update.event.representative_position == {"x": 15.0, "y": 15.0}
    assert analyzer.zone_for_event(update.event).zone_id == "zone-1"


def test_stage_four_position_priority_and_invalid_values():
    detector = NearMissEventDetector()
    base = {
        "pedestrian_track_id": 1,
        "vehicle_track_id": 8,
        "vehicle_class": "car",
        "timestamp": 1.0,
        "risk_level": "HIGH",
        "trajectory_conflict": True,
        "estimated_time_to_conflict": 0.4,
        "interaction_status": "approaching",
        "pedestrian_position": {"x": 10, "y": 10},
        "vehicle_position": {"x": 20, "y": 20},
        "conflict_position": {"x": 30, "y": 30},
        "representative_position": {"x": 40, "y": 40},
        "position": {"x": 50, "y": 50},
    }
    update = detector.process_interaction(base)
    assert update.event.representative_position == {"x": 30.0, "y": 30.0}

    invalid = dict(base)
    invalid["timestamp"] = 2.0
    invalid["conflict_position"] = {"x": "30", "y": True}
    invalid["representative_position"] = {"x": float("inf"), "y": 40}
    invalid["position"] = {"x": float("nan"), "y": 50}
    invalid_update = detector.process_interaction(invalid)
    assert invalid_update.event.representative_position == {"x": 15.0, "y": 15.0}


def test_zero_conflict_time_is_retained_and_invalid_values_are_excluded():
    analyzer = HotspotAnalyzer(90, 90)
    zero = event("event-zero", 10, 10, time_to_conflict=0.0)
    invalid = event("event-invalid", 11, 11, time_to_conflict=float("inf"))
    invalid["minimum_estimated_time_to_conflict"] = float("nan")
    summary = analyzer.analyze([zero, invalid])
    assert summary["zones"][0]["event_count"] == 2
    assert summary["zones"][0]["minimum_estimated_time_to_conflict"] == 0.0


@pytest.mark.parametrize("track_id", [None, "1", True, -1])
def test_invalid_track_ids_are_excluded_from_hotspot_statistics(track_id):
    analyzer = HotspotAnalyzer(90, 90)
    record = event("event-invalid-id", 10, 10)
    record["pedestrian_track_id"] = track_id
    assert analyzer.analyze([record])["total_events"] == 0


def test_vehicle_classes_and_distinct_tracks_are_aggregated():
    analyzer = HotspotAnalyzer(90, 90)
    summary = analyzer.analyze(
        [
            event("event-1", 10, 10, pedestrian_id=1, vehicle_id=8, vehicle_class="car"),
            event("event-2", 11, 11, pedestrian_id=2, vehicle_id=9, vehicle_class="bus"),
        ]
    )
    zone = summary["zones"][0]
    assert zone["events_by_vehicle_class"] == {"car": 1, "bus": 1}
    assert zone["pedestrian_track_count"] == 2
    assert zone["vehicle_track_count"] == 2


def test_duration_average_and_minimum_conflict_time():
    analyzer = HotspotAnalyzer(90, 90)
    summary = analyzer.analyze(
        [
            event("event-1", 10, 10, duration=1.0, time_to_conflict=0.4),
            event("event-2", 11, 11, duration=3.0, time_to_conflict=0.2),
        ]
    )
    zone = summary["zones"][0]
    assert zone["average_event_duration_seconds"] == pytest.approx(2.0)
    assert zone["minimum_estimated_time_to_conflict"] == pytest.approx(0.2)


def test_severity_thresholds_are_configurable():
    config = HotspotConfig(medium_event_count=2, high_event_count=3)
    analyzer = HotspotAnalyzer(90, 90, config)
    records = [event(f"event-{i}", 10, 10) for i in range(1, 4)]
    assert analyzer.analyze(records)["zones"][0]["severity"] == "HIGH"
    assert analyzer.analyze(records[:2])["zones"][0]["severity"] == "MEDIUM"
    assert analyzer.analyze(records[:1])["zones"][0]["severity"] == "LOW"
    assert analyzer.analyze([])["zones"][0]["severity"] == "NONE"


def test_ranking_uses_count_then_zone_id_tie_breaking():
    analyzer = HotspotAnalyzer(90, 90)
    summary = analyzer.analyze(
        [
            event("event-1", 10, 10),
            event("event-2", 40, 10),
            event("event-3", 40, 10),
        ]
    )
    assert [zone["zone_id"] for zone in summary["ranking"][:3]] == [
        "zone-2",
        "zone-1",
        "zone-3",
    ]
    assert summary["highest_risk_zones"] == ["zone-2"]
    assert summary["total_events"] == 3


def test_multiple_events_same_zone_are_aggregated():
    analyzer = HotspotAnalyzer(90, 90)
    summary = analyzer.analyze(
        [event("event-1", 5, 5), event("event-2", 20, 20)]
    )
    assert summary["zones"][0]["event_count"] == 2


def test_missing_event_id_is_not_counted():
    analyzer = HotspotAnalyzer(90, 90)
    record = event("event-1", 10, 10)
    record["event_id"] = None
    assert analyzer.analyze([record])["total_events"] == 0


def test_invalid_configuration_values_raise():
    with pytest.raises(ValueError):
        HotspotConfig(rows=0)
    with pytest.raises(ValueError):
        HotspotConfig(columns=0)
    with pytest.raises(ValueError):
        HotspotConfig(medium_event_count=0)
    with pytest.raises(ValueError):
        HotspotConfig(medium_event_count=3, high_event_count=2)
    with pytest.raises(ValueError):
        create_camera_zones(0, 10)
