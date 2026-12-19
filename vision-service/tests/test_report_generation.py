import copy
import csv
import json

import pytest

from app.report_generation import (
    build_report,
    write_candidate_events_csv,
    write_hotspot_zones_csv,
    write_json_report,
    write_reports,
)


def event(event_id="event-1", vehicle_class="car"):
    return {
        "event_id": event_id,
        "pedestrian_track_id": 1,
        "vehicle_track_id": 8,
        "vehicle_class": vehicle_class,
        "start_timestamp": 1.0,
        "last_observed_timestamp": 1.0,
        "end_timestamp": 1.0,
        "duration_seconds": 0.0,
        "observation_count": 1,
        "peak_risk_level": "HIGH",
        "minimum_estimated_time_to_conflict": 0.0,
        "peak_interaction_status": "approaching",
        "interaction_status_history": ["approaching"],
        "event_status": "CLOSED",
    }


def hotspot_summary():
    zones = [
        {
            "zone_id": "zone-1",
            "boundaries": {"zone_id": "zone-1", "x1": 0, "y1": 0, "x2": 10, "y2": 10},
            "event_count": 1,
            "high_risk_event_count": 1,
            "pedestrian_track_count": 1,
            "vehicle_track_count": 1,
            "events_by_vehicle_class": {"car": 1},
            "average_event_duration_seconds": 0.0,
            "minimum_estimated_time_to_conflict": 0.0,
            "severity": "LOW",
        },
        {
            "zone_id": "zone-2",
            "boundaries": {"zone_id": "zone-2", "x1": 10, "y1": 0, "x2": 20, "y2": 10},
            "event_count": 0,
            "high_risk_event_count": 0,
            "pedestrian_track_count": 0,
            "vehicle_track_count": 0,
            "events_by_vehicle_class": {},
            "average_event_duration_seconds": None,
            "minimum_estimated_time_to_conflict": None,
            "severity": "NONE",
        },
    ]
    return {
        "zones": zones,
        "ranking": list(reversed(zones)),
        "highest_risk_zones": ["zone-1"],
        "total_events": 1,
        "zones_without_events": ["zone-2"],
    }


def warning_summary():
    return {
        "total_alerts": 1,
        "active_alerts": 0,
        "resolved_alerts": 1,
        "alerts_by_risk_level": {"MEDIUM": 0, "HIGH": 1},
        "alerts_by_status": {"ACTIVE": 0, "UPDATED": 0, "RESOLVED": 1},
        "alerts": [
            {
                "alert_id": "alert-1-8-1",
                "pedestrian_track_id": 1,
                "vehicle_track_id": 8,
                "vehicle_class": "car",
                "risk_level": "HIGH",
                "peak_risk_level": "HIGH",
                "alert_message": "CRITICAL: High-risk, detected",
                "event_timestamp": 1.0,
                "status": "RESOLVED",
                "resolved_timestamp": 2.0,
            }
        ],
    }


def build_sample_report():
    detections = [
        {"class_name": "pedestrian", "track_id": 1},
        {"class_name": "car", "track_id": 8},
        {"class_name": "bus", "track_id": 9},
    ]
    interactions = [
        {
            "pedestrian_track_id": 1,
            "vehicle_track_id": 8,
            "risk_level": "HIGH",
            "timestamp": 1.0,
            "estimated_time_to_conflict": 0.0,
        },
        {
            "pedestrian_track_id": 1,
            "vehicle_track_id": 8,
            "risk_level": "LOW",
            "timestamp": 2.0,
            "estimated_time_to_conflict": None,
        },
    ]
    return build_report(
        video_filename="道路,night.mp4",
        video_dimensions=(2160, 3840),
        fps=25.0,
        total_frames=293,
        processed_frames=293,
        video_duration_seconds=11.72,
        detections_by_class={"bus": 1, "car": 1, "pedestrian": 1},
        detection_records=detections,
        interaction_records=interactions,
        candidate_events=[event()],
        hotspot_summary=hotspot_summary(),
        warning_summary=warning_summary(),
        analysis_timestamp="2026-12-19T12:00:00+00:00",
    )


def test_complete_json_report_structure_and_values():
    report = build_sample_report()
    assert report["schema_version"] == "roadguard.report.v1"
    assert report["video_analysis"]["video_filename"] == "道路,night.mp4"
    assert report["detection_summary"]["total_detections"] == 3
    assert report["detection_summary"]["vehicle_class_distribution"] == {
        "bus": 1,
        "car": 1,
    }
    assert report["interaction_risk_summary"]["risk_counts"]["HIGH"] == 1
    assert report["interaction_risk_summary"]["risk_counts"]["LOW"] == 1
    assert report["near_miss_candidate_events"][0]["event_id"] == "event-1"
    assert report["camera_hotspot_summary"]["ranking"]
    assert report["warning_alert_summary"]["alerts"][0]["alert_id"] == "alert-1-8-1"
    assert len(report["limitations"]) == 5


def test_empty_input_handling():
    report = build_report(
        video_filename="empty.mp4",
        video_dimensions=(1, 1),
        fps=1.0,
        total_frames=0,
        processed_frames=0,
        video_duration_seconds=0.0,
    )
    assert report["detection_summary"]["total_detections"] == 0
    assert report["interaction_risk_summary"]["interaction_pairs"] == []
    assert report["near_miss_candidate_events"] == []
    assert report["camera_hotspot_summary"]["zones"] == []
    assert report["warning_alert_summary"]["alerts"] == []


def test_missing_optional_values_and_valid_zero_values_are_preserved():
    report = build_report(
        video_filename="sample.mp4",
        video_dimensions=(10, 10),
        fps=1.0,
        total_frames=1,
        processed_frames=1,
        video_duration_seconds=0.0,
        candidate_events=[event()],
    )
    candidate = report["near_miss_candidate_events"][0]
    assert candidate["end_timestamp"] == 1.0
    assert candidate["minimum_estimated_time_to_conflict"] == 0.0
    assert report["warning_alert_summary"]["alerts"] == []


def test_numeric_serialization_and_utf8_json(tmp_path):
    report = build_sample_report()
    path = write_json_report(report, tmp_path / "report.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["video_analysis"]["fps"] == 25.0
    assert "道路" in path.read_text(encoding="utf-8")


def test_non_finite_values_cannot_be_written_as_json(tmp_path):
    report = build_sample_report()
    report["camera_hotspot_summary"]["zones"][0][
        "average_event_duration_seconds"
    ] = float("nan")
    with pytest.raises(ValueError):
        write_json_report(report, tmp_path / "invalid.json")


def test_non_finite_csv_values_are_rejected_without_partial_replacement(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("existing\n", encoding="utf-8")
    invalid = event()
    invalid["interaction_status_history"] = [float("nan")]
    with pytest.raises(ValueError):
        write_candidate_events_csv([invalid], path)
    assert path.read_text(encoding="utf-8") == "existing\n"


def test_candidate_csv_headers_escaping_and_utf8(tmp_path):
    path = write_candidate_events_csv(
        [event(vehicle_class="car, 夜")], tmp_path / "events.csv"
    )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["vehicle_class"] == "car, 夜"
    assert rows[0]["minimum_estimated_time_to_conflict"] == "0.0"
    assert list(rows[0]) == [
        "event_id",
        "pedestrian_track_id",
        "vehicle_track_id",
        "vehicle_class",
        "start_timestamp",
        "end_timestamp",
        "duration_seconds",
        "observation_count",
        "peak_risk_level",
        "minimum_estimated_time_to_conflict",
        "interaction_status_history",
        "event_status",
    ]


def test_hotspot_csv_headers_rankings_and_empty_values(tmp_path):
    path = write_hotspot_zones_csv(hotspot_summary(), tmp_path / "zones.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["ranking"] == "2"
    assert rows[1]["ranking"] == "1"
    assert rows[1]["average_event_duration_seconds"] == ""
    assert rows[1]["event_count"] == "0"


def test_alert_summary_and_deterministic_output(tmp_path):
    first = build_sample_report()
    second = build_sample_report()
    assert first == second
    first_path = write_json_report(first, tmp_path / "first.json")
    second_path = write_json_report(second, tmp_path / "second.json")
    assert first_path.read_bytes() == second_path.read_bytes()


def test_input_records_are_not_mutated():
    candidate = event()
    hotspot = hotspot_summary()
    warning = warning_summary()
    original = copy.deepcopy((candidate, hotspot, warning))
    build_report(
        video_filename="sample.mp4",
        video_dimensions=(10, 10),
        fps=1.0,
        total_frames=1,
        processed_frames=1,
        video_duration_seconds=1.0,
        candidate_events=[candidate],
        hotspot_summary=hotspot,
        warning_summary=warning,
    )
    assert (candidate, hotspot, warning) == original


@pytest.mark.parametrize(
    "kwargs",
    [
        {"video_filename": ""},
        {"video_dimensions": (0, 10)},
        {"fps": float("nan")},
        {"total_frames": -1},
        {"processed_frames": True},
        {"video_duration_seconds": float("inf")},
    ],
)
def test_invalid_report_data_is_rejected(kwargs):
    defaults = {
        "video_filename": "sample.mp4",
        "video_dimensions": (10, 10),
        "fps": 1.0,
        "total_frames": 1,
        "processed_frames": 1,
        "video_duration_seconds": 1.0,
    }
    defaults.update(kwargs)
    with pytest.raises(ValueError):
        build_report(**defaults)


def test_inconsistent_detection_summary_is_rejected():
    with pytest.raises(ValueError):
        build_report(
            video_filename="sample.mp4",
            video_dimensions=(10, 10),
            fps=1.0,
            total_frames=1,
            processed_frames=1,
            video_duration_seconds=1.0,
            detections_by_class={"car": 2},
            detection_records=[{"class_name": "car", "track_id": 1}],
        )


@pytest.mark.parametrize(
    "hotspots, warnings",
    [
        ({"zones": [None], "ranking": []}, None),
        ({"zones": [], "ranking": [None]}, None),
        (None, {"alerts": [None]}),
    ],
)
def test_malformed_stage_summaries_are_rejected(hotspots, warnings):
    with pytest.raises(ValueError):
        build_report(
            video_filename="sample.mp4",
            video_dimensions=(10, 10),
            fps=1.0,
            total_frames=1,
            processed_frames=1,
            video_duration_seconds=1.0,
            hotspot_summary=hotspots,
            warning_summary=warnings,
        )


def test_output_directory_is_created_and_source_is_not_overwritten(tmp_path):
    report = build_sample_report()
    source = tmp_path / "sample.mp4"
    source.write_bytes(b"input")
    paths = write_reports(report, tmp_path / "reports", "sample", source_path=source)
    assert all(path.is_file() for path in paths.values())
    assert source.read_bytes() == b"input"
    colliding_source = tmp_path / "sample-road-safety-report.json"
    colliding_source.write_bytes(b"input")
    with pytest.raises(ValueError):
        write_reports(report, tmp_path, "sample", source_path=colliding_source)
