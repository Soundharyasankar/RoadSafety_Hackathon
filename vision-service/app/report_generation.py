from __future__ import annotations

import copy
import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any, Iterable


REPORT_SCHEMA_VERSION = "roadguard.report.v1"

LIMITATIONS = [
    "Image-space estimates are not physically calibrated real-world TTC.",
    "Near-miss records are candidate events, not confirmed collisions.",
    "Camera zones represent image-space regions, not geographic locations.",
    "Results depend on lighting, camera angle, detection quality, and tracking stability.",
    "Risk estimates are based on heuristic trajectory analysis.",
]


def _finite_number(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return number


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _record(value: Any, name: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return copy.deepcopy(value)
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        result = as_dict()
        if isinstance(result, dict):
            return copy.deepcopy(result)
    raise ValueError(f"{name} must be a mapping or expose as_dict()")


def _sorted_mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {str(key): copy.deepcopy(value[key]) for key in sorted(value, key=str)}


def _flatten_detections(
    detection_records: Iterable[Any] | None,
) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for item in detection_records or []:
        if isinstance(item, dict) and isinstance(item.get("detections"), list):
            flattened.extend(
                _record(detection, "detection record")
                for detection in item["detections"]
            )
        else:
            flattened.append(_record(item, "detection record"))
    return flattened


def _detection_summary(
    detections_by_class: dict[str, Any] | None,
    detection_records: Iterable[Any] | None,
) -> dict[str, Any]:
    records = _flatten_detections(detection_records)
    counts: dict[str, int] = {}
    record_counts: dict[str, int] = {}
    for detection in records:
        class_name = detection.get("class_name")
        if not isinstance(class_name, str) or not class_name:
            raise ValueError("each detection must have a class_name")
        record_counts[class_name] = record_counts.get(class_name, 0) + 1

    if detections_by_class is not None:
        if not isinstance(detections_by_class, dict):
            raise ValueError("detections_by_class must be a mapping")
        for class_name, count in detections_by_class.items():
            counts[str(class_name)] = _non_negative_int(
                count, f"detection count for {class_name}"
            )
        if records and counts != record_counts:
            raise ValueError("detections_by_class does not match detection records")
    else:
        counts = record_counts

    pedestrian_count = counts.get("pedestrian", 0)
    vehicle_distribution = {
        class_name: count
        for class_name, count in sorted(counts.items())
        if class_name != "pedestrian"
    }
    pedestrian_ids = sorted(
        {
            detection.get("track_id")
            for detection in records
            if isinstance(detection.get("track_id"), int)
            and not isinstance(detection.get("track_id"), bool)
            and detection["track_id"] >= 0
            and detection.get("class_name") == "pedestrian"
        }
    )
    vehicle_ids = sorted(
        {
            detection.get("track_id")
            for detection in records
            if isinstance(detection.get("track_id"), int)
            and not isinstance(detection.get("track_id"), bool)
            and detection["track_id"] >= 0
            and detection.get("class_name") != "pedestrian"
        }
    )
    return {
        "total_detections": sum(counts.values()),
        "pedestrian_detection_count": pedestrian_count,
        "vehicle_detection_count": sum(vehicle_distribution.values()),
        "vehicle_class_distribution": vehicle_distribution,
        "unique_pedestrian_track_ids": pedestrian_ids,
        "unique_vehicle_track_ids": vehicle_ids,
    }


def _interaction_summary(interactions: Iterable[Any] | None) -> dict[str, Any]:
    records = [_record(item, "interaction record") for item in interactions or []]
    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    pairs: dict[tuple[Any, Any], dict[str, Any]] = {}
    for record in records:
        risk = record.get("risk_level")
        pedestrian_id = record.get("pedestrian_track_id")
        vehicle_id = record.get("vehicle_track_id")
        timestamp = record.get("timestamp")
        if (
            risk not in counts
            or isinstance(pedestrian_id, bool)
            or not isinstance(pedestrian_id, int)
            or pedestrian_id < 0
            or isinstance(vehicle_id, bool)
            or not isinstance(vehicle_id, int)
            or vehicle_id < 0
        ):
            raise ValueError("interaction records contain invalid risk or track IDs")
        _finite_number(timestamp, "interaction timestamp", minimum=0.0)
        estimated_time = record.get("estimated_time_to_conflict")
        if estimated_time is not None:
            _finite_number(
                estimated_time,
                "interaction estimated_time_to_conflict",
                minimum=0.0,
            )
        counts[risk] += 1
        pair = (pedestrian_id, vehicle_id)
        pair_record = pairs.setdefault(
            pair,
            {
                "pedestrian_track_id": pair[0],
                "vehicle_track_id": pair[1],
                "observations": [],
            },
        )
        pair_record["observations"].append(record)
    pair_details = sorted(
        pairs.values(),
        key=lambda pair: (
            str(pair["pedestrian_track_id"]),
            str(pair["vehicle_track_id"]),
        ),
    )
    for pair in pair_details:
        pair["observations"].sort(
            key=lambda observation: (
                observation.get("timestamp")
                if isinstance(observation.get("timestamp"), (int, float))
                and not isinstance(observation.get("timestamp"), bool)
                else float("inf")
            )
        )
    return {
        "total_interaction_observations": len(records),
        "risk_counts": counts,
        "interaction_pairs": pair_details,
    }


def _event_records(events: Iterable[Any] | None) -> list[dict[str, Any]]:
    records = [_record(item, "candidate event") for item in events or []]
    if any(
        not isinstance(event.get("event_id"), str) or not event["event_id"]
        for event in records
    ):
        raise ValueError("candidate events must have non-empty event_id values")
    return sorted(records, key=lambda event: str(event.get("event_id", "")))


def _hotspot_report(summary: dict[str, Any] | None) -> dict[str, Any]:
    if summary is None:
        return {
            "zones": [],
            "ranking": [],
            "highest_risk_zones": [],
            "total_events": 0,
            "zones_without_events": [],
        }
    if not isinstance(summary, dict):
        raise ValueError("hotspot summary must be a mapping")
    if not isinstance(summary.get("zones"), list) or not isinstance(
        summary.get("ranking"), list
    ):
        raise ValueError("hotspot summary zones and ranking must be lists")
    if any(not isinstance(zone, dict) for zone in summary["zones"]):
        raise ValueError("hotspot zones must be mappings")
    if any(not isinstance(zone, dict) for zone in summary["ranking"]):
        raise ValueError("hotspot ranking entries must be mappings")
    result = copy.deepcopy(summary)
    result["zones"] = [copy.deepcopy(zone) for zone in summary["zones"]]
    result["ranking"] = [copy.deepcopy(zone) for zone in summary["ranking"]]
    return result


def _warning_report(summary: dict[str, Any] | None) -> dict[str, Any]:
    if summary is None:
        return {
            "total_alerts": 0,
            "active_alerts": 0,
            "resolved_alerts": 0,
            "alerts_by_risk_level": {"MEDIUM": 0, "HIGH": 0},
            "alerts_by_status": {"ACTIVE": 0, "UPDATED": 0, "RESOLVED": 0},
            "alerts": [],
        }
    if not isinstance(summary, dict):
        raise ValueError("warning summary must be a mapping")
    if not isinstance(summary.get("alerts"), list):
        raise ValueError("warning summary alerts must be a list")
    if any(not isinstance(alert, dict) for alert in summary["alerts"]):
        raise ValueError("warning alerts must be mappings")
    result = copy.deepcopy(summary)
    result["alerts"] = sorted(
        [copy.deepcopy(alert) for alert in summary["alerts"]],
        key=lambda alert: str(alert.get("alert_id", "")),
    )
    return result


def build_report(
    *,
    video_filename: str,
    video_dimensions: tuple[int, int],
    fps: float,
    total_frames: int,
    processed_frames: int,
    video_duration_seconds: float,
    detections_by_class: dict[str, Any] | None = None,
    detection_records: Iterable[Any] | None = None,
    interaction_records: Iterable[Any] | None = None,
    candidate_events: Iterable[Any] | None = None,
    hotspot_summary: dict[str, Any] | None = None,
    warning_summary: dict[str, Any] | None = None,
    analysis_timestamp: str | None = None,
    processing_status: str = "completed",
) -> dict[str, Any]:
    """Build a JSON-serializable report from completed pipeline outputs."""
    if not isinstance(video_filename, str) or not video_filename.strip():
        raise ValueError("video_filename must be a non-empty string")
    if (
        not isinstance(video_dimensions, tuple)
        or len(video_dimensions) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in video_dimensions
        )
    ):
        raise ValueError("video_dimensions must contain two positive integers")
    if not isinstance(processing_status, str) or not processing_status.strip():
        raise ValueError("processing_status must be a non-empty string")
    if analysis_timestamp is None:
        analysis_timestamp = datetime.now(timezone.utc).isoformat()
    if not isinstance(analysis_timestamp, str) or not analysis_timestamp.strip():
        raise ValueError("analysis_timestamp must be a non-empty string")

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": "road-safety-analysis",
        "video_analysis": {
            "video_filename": video_filename,
            "video_width": video_dimensions[0],
            "video_height": video_dimensions[1],
            "fps": _finite_number(fps, "fps", minimum=0.0),
            "total_frames": _non_negative_int(total_frames, "total_frames"),
            "processed_frames": _non_negative_int(
                processed_frames, "processed_frames"
            ),
            "video_duration_seconds": _finite_number(
                video_duration_seconds, "video_duration_seconds", minimum=0.0
            ),
            "analysis_timestamp": analysis_timestamp,
            "processing_status": processing_status,
        },
        "detection_summary": _detection_summary(
            detections_by_class, detection_records
        ),
        "interaction_risk_summary": _interaction_summary(interaction_records),
        "near_miss_candidate_events": _event_records(candidate_events),
        "camera_hotspot_summary": _hotspot_report(hotspot_summary),
        "warning_alert_summary": _warning_report(warning_summary),
        "limitations": list(LIMITATIONS),
    }
    if report["video_analysis"]["fps"] <= 0:
        raise ValueError("fps must be greater than zero")
    return report


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError(f"unsupported report value: {type(value).__name__}")


def _atomic_text_write(
    path: Path,
    write_content: Any,
    *,
    newline: str,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline=newline,
            delete=False,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        ) as handle:
            temporary_path = handle.name
            write_content(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise
    return path


def write_json_report(report: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)

    def write_content(handle: Any) -> None:
        json.dump(
            report,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
        )
        handle.write("\n")

    return _atomic_text_write(path, write_content, newline="\n")


EVENT_FIELDS = [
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

HOTSPOT_FIELDS = [
    "zone_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "event_count",
    "high_risk_event_count",
    "pedestrian_track_count",
    "vehicle_track_count",
    "events_by_vehicle_class",
    "average_event_duration_seconds",
    "minimum_estimated_time_to_conflict",
    "severity",
    "ranking",
]


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    return value


def write_candidate_events_csv(
    events: Iterable[Any], output_path: str | Path
) -> Path:
    path = Path(output_path)
    records = _event_records(events)

    def write_content(handle: Any) -> None:
        writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for event in records:
            writer.writerow(
                {
                    field: _csv_value(
                        event.get(field)
                        if field != "interaction_status_history"
                        else event.get(field, [])
                    )
                    for field in EVENT_FIELDS
                }
            )

    return _atomic_text_write(path, write_content, newline="")


def write_hotspot_zones_csv(
    hotspot_summary: dict[str, Any] | None, output_path: str | Path
) -> Path:
    path = Path(output_path)
    summary = _hotspot_report(hotspot_summary)
    ranking = {
        zone.get("zone_id"): index
        for index, zone in enumerate(summary["ranking"], start=1)
        if isinstance(zone, dict)
    }
    rows = []
    for zone in summary["zones"]:
        boundaries = zone.get("boundaries", {})
        rows.append(
            {
                "zone_id": zone.get("zone_id"),
                "x1": boundaries.get("x1"),
                "y1": boundaries.get("y1"),
                "x2": boundaries.get("x2"),
                "y2": boundaries.get("y2"),
                "event_count": zone.get("event_count"),
                "high_risk_event_count": zone.get("high_risk_event_count"),
                "pedestrian_track_count": zone.get("pedestrian_track_count"),
                "vehicle_track_count": zone.get("vehicle_track_count"),
                "events_by_vehicle_class": zone.get("events_by_vehicle_class"),
                "average_event_duration_seconds": zone.get(
                    "average_event_duration_seconds"
                ),
                "minimum_estimated_time_to_conflict": zone.get(
                    "minimum_estimated_time_to_conflict"
                ),
                "severity": zone.get("severity"),
                "ranking": ranking.get(zone.get("zone_id")),
            }
        )
    def write_content(handle: Any) -> None:
        writer = csv.DictWriter(handle, fieldnames=HOTSPOT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in HOTSPOT_FIELDS})

    return _atomic_text_write(path, write_content, newline="")


def write_reports(
    report: dict[str, Any],
    output_directory: str | Path,
    basename: str,
    *,
    source_path: str | Path | None = None,
) -> dict[str, Path]:
    if not isinstance(basename, str) or not basename.strip():
        raise ValueError("basename must be a non-empty string")
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": directory / f"{basename}-road-safety-report.json",
        "candidate_events_csv": directory / f"{basename}-candidate-events.csv",
        "hotspots_csv": directory / f"{basename}-hotspot-zones.csv",
    }
    if source_path is not None:
        source = Path(source_path).resolve()
        if any(path.resolve() == source for path in paths.values()):
            raise ValueError("report output must not overwrite the source video")
    write_json_report(report, paths["json"])
    write_candidate_events_csv(
        report["near_miss_candidate_events"], paths["candidate_events_csv"]
    )
    write_hotspot_zones_csv(
        report["camera_hotspot_summary"], paths["hotspots_csv"]
    )
    return paths
