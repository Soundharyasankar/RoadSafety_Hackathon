"""Reusable Stage 1-7 ROADGUARD video-analysis pipeline."""

from __future__ import annotations

import cv2
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .detection.vehicle_detection import VehiclePedestrianDetector
from .hotspot_analytics import HotspotAnalyzer, HotspotConfig
from .interaction_analysis import RiskThresholds, analyze_frame
from .movement_analysis import TrajectoryAnalyzer
from .near_miss_detection import NearMissConfig, NearMissEventDetector
from .report_generation import build_report, write_reports
from .video_processing import process_video
from .warning_system import WarningAlert, WarningConfig, WarningManager


SUPPORTED_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class PipelineResult:
    """All outputs produced by one isolated execution of Stages 1-7."""

    video_path: Path
    output_directory: Path
    annotated_video_path: Path
    report_paths: dict[str, Path]
    video_dimensions: tuple[int, int]
    fps: float
    total_frames: int
    result: dict[str, Any]
    movement_by_frame: dict[int, list[dict[str, Any]]]
    interaction_by_frame: dict[int, list[dict[str, Any]]]
    candidate_events: list[dict[str, Any]]
    hotspot_summary: dict[str, Any]
    warning_summary: dict[str, Any]
    report: dict[str, Any]
    box_violations: list[tuple[int, dict[str, Any]]]
    confidence_by_class: dict[str, list[float]]
    track_frames: dict[int, list[int]]
    duplicate_candidates: list[tuple[int, Any, Any, float]]
    trajectory_examples: dict[tuple[str, int], dict[str, Any]]
    trajectory_trails: dict[tuple[str, int], list[dict[str, float]]]
    latest_interactions: dict[tuple[int, int], dict[str, Any]]


def intersection_over_union(
    first: dict[str, float], second: dict[str, float]
) -> float:
    x1 = max(first["x1"], second["x1"])
    y1 = max(first["y1"], second["y1"])
    x2 = min(first["x2"], second["x2"])
    y2 = min(first["y2"], second["y2"])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = (first["x2"] - first["x1"]) * (first["y2"] - first["y1"])
    second_area = (second["x2"] - second["x1"]) * (second["y2"] - second["y1"])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def draw_detections(
    frame: Any,
    detections: list[dict[str, Any]],
    movements: list[dict[str, Any]],
    analyzer: TrajectoryAnalyzer,
    hotspot_summary: dict[str, Any] | None = None,
    active_alerts: list[WarningAlert] | None = None,
) -> Any:
    if hotspot_summary is not None:
        severity_colors = {
            "NONE": (110, 110, 110),
            "LOW": (140, 200, 140),
            "MEDIUM": (0, 190, 255),
            "HIGH": (0, 0, 255),
        }
        for zone in hotspot_summary["zones"]:
            boundaries = zone["boundaries"]
            color = severity_colors[zone["severity"]]
            start = (boundaries["x1"], boundaries["y1"])
            end = (boundaries["x2"], boundaries["y2"])
            cv2.rectangle(frame, start, end, color, 2)
            cv2.putText(
                frame,
                f"{zone['zone_id']} events={zone['event_count']}",
                (start[0] + 8, min(frame.shape[0] - 10, start[1] + 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )
    for index, alert in enumerate(active_alerts or []):
        color = (0, 0, 255) if alert.risk_level == "HIGH" else (0, 165, 255)
        if alert.pedestrian_position and alert.vehicle_position:
            midpoint = (
                int((alert.pedestrian_position["x"] + alert.vehicle_position["x"]) / 2),
                int((alert.pedestrian_position["y"] + alert.vehicle_position["y"]) / 2),
            )
        else:
            midpoint = (20, 60 + index * 32)
        cv2.circle(frame, midpoint, 14, color, 3)
        text = (
            f"{alert.risk_level} P{alert.pedestrian_track_id}/"
            f"V{alert.vehicle_track_id}: {alert.alert_message}"
        )
        cv2.putText(
            frame,
            text,
            (20, min(frame.shape[0] - 12, 30 + index * 32)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
    movement_by_track = {
        (movement["class_name"], movement["track_id"]): movement
        for movement in movements
    }
    for key, trail in analyzer.trail_points.items():
        if len(trail) < 2:
            continue
        color = (0, 0, 255) if key[0] == "pedestrian" else (0, 200, 0)
        points = [(int(point.x), int(point.y)) for point in trail]
        for start, end in zip(points, points[1:]):
            cv2.line(frame, start, end, color, 3)
    for detection in detections:
        box = detection["bounding_box"]
        start = (int(box["x1"]), int(box["y1"]))
        end = (int(box["x2"]), int(box["y2"]))
        color = (0, 0, 255) if detection["class_name"] == "pedestrian" else (0, 200, 0)
        cv2.rectangle(frame, start, end, color, 2)
        center = movement_by_track.get(
            (detection["class_name"], detection["track_id"]), {}
        ).get("current_center")
        if center:
            center_point = (int(center["x"]), int(center["y"]))
            cv2.circle(frame, center_point, 7, (255, 255, 0), -1)
            previous = movement_by_track[
                (detection["class_name"], detection["track_id"])
            ].get("previous_center")
            if previous:
                cv2.arrowedLine(
                    frame,
                    (int(previous["x"]), int(previous["y"])),
                    center_point,
                    (255, 255, 0),
                    3,
                    tipLength=0.25,
                )
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        if detection["track_id"] is not None:
            label += f" id={detection['track_id']}"
        cv2.putText(
            frame,
            label,
            (start[0], max(20, start[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    return frame


def _read_video_metadata(video_path: Path) -> tuple[int, int, float, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"unable to open video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if width < 1 or height < 1 or fps <= 0 or total_frames < 1:
        raise ValueError("video metadata is invalid")
    return width, height, fps, total_frames


def run_analysis(
    video_path: str | Path,
    output_directory: str | Path,
    *,
    model_path: str | Path | None = None,
    sample_every: int = 1,
    max_frames: int | None = None,
    trail_points: int = 30,
    smoothing_alpha: float = 0.35,
    prediction_horizon: float = 2.0,
    conflict_distance: float = 80.0,
    event_gap_tolerance: float = 0.5,
    hotspot_rows: int = 3,
    hotspot_columns: int = 3,
    hotspot_medium_events: int = 2,
    hotspot_high_events: int = 4,
    alert_resolution_timeout: float = 0.5,
    alert_cooldown: float = 0.5,
    annotated_output_path: str | Path | None = None,
    detector: VehiclePedestrianDetector | None = None,
    detector_factory: Callable[[str | None], VehiclePedestrianDetector] | None = None,
    process_video_runner: Callable[..., dict[str, Any]] = process_video,
    event_callback: Callable[[str, Any], None] | None = None,
) -> PipelineResult:
    """Execute the existing stages once, with fresh state for every call."""
    source = Path(video_path)
    if not source.is_file():
        raise ValueError(f"video file does not exist: {source}")
    if source.suffix.lower() not in SUPPORTED_VIDEO_SUFFIXES:
        raise ValueError("supported video formats are mp4, avi, mov, and mkv")
    if sample_every < 1:
        raise ValueError("sample_every must be at least 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    if trail_points < 1:
        raise ValueError("trail_points must be at least 1")
    if not 0 < smoothing_alpha <= 1:
        raise ValueError("smoothing_alpha must be greater than 0 and at most 1")

    width, height, fps, total_frames = _read_video_metadata(source)
    output_directory_path = Path(output_directory)
    output_directory_path.mkdir(parents=True, exist_ok=True)
    risk_thresholds = RiskThresholds(
        prediction_horizon_seconds=prediction_horizon,
        conflict_distance_pixels=conflict_distance,
    )
    near_miss_config = NearMissConfig(event_gap_tolerance_seconds=event_gap_tolerance)
    hotspot_config = HotspotConfig(
        rows=hotspot_rows,
        columns=hotspot_columns,
        medium_event_count=hotspot_medium_events,
        high_event_count=hotspot_high_events,
    )
    warning_config = WarningConfig(
        resolution_timeout_seconds=alert_resolution_timeout,
        cooldown_seconds=alert_cooldown,
    )
    configured_model = None if model_path is None else str(model_path)
    if detector is None:
        factory = detector_factory or VehiclePedestrianDetector
        detector = factory(configured_model)

    annotated_path = Path(annotated_output_path) if annotated_output_path else (
        output_directory_path / f"{source.stem}-annotated.mp4"
    )
    if annotated_path.resolve() == source.resolve():
        raise ValueError("annotated output must not overwrite the source video")
    report_output_paths = {
        output_directory_path / f"{source.stem}-road-safety-report.json",
        output_directory_path / f"{source.stem}-candidate-events.csv",
        output_directory_path / f"{source.stem}-hotspot-zones.csv",
    }
    output_paths = {annotated_path, *report_output_paths}
    if any(path.exists() for path in output_paths):
        raise ValueError("analysis output already exists; choose a different output directory")
    if annotated_path.resolve() in {path.resolve() for path in report_output_paths}:
        raise ValueError("annotated output must not overwrite a report artifact")
    annotated_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(annotated_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        annotated_path.unlink(missing_ok=True)
        raise ValueError(f"unable to create annotated output: {annotated_path}")

    box_violations: list[tuple[int, dict[str, Any]]] = []
    all_frames: list[dict[str, Any]] = []
    movement_by_frame: dict[int, list[dict[str, Any]]] = {}
    interaction_by_frame: dict[int, list[dict[str, Any]]] = {}
    trajectory_analyzer = TrajectoryAnalyzer(
        max_history_points=trail_points,
        smoothing_alpha=smoothing_alpha,
    )
    near_miss_detector = NearMissEventDetector(near_miss_config)
    hotspot_analyzer = HotspotAnalyzer(width, height, hotspot_config)
    warning_manager = WarningManager(warning_config)
    last_frame_timestamp: float | None = None

    def annotate(frame_index: int, frame: Any, detections: list[dict[str, Any]]) -> None:
        nonlocal last_frame_timestamp
        for detection in detections:
            box = detection["bounding_box"]
            if not (
                0 <= box["x1"] <= box["x2"] <= width
                and 0 <= box["y1"] <= box["y2"] <= height
                and box["x2"] > box["x1"]
                and box["y2"] > box["y1"]
            ):
                box_violations.append((frame_index, detection))
        all_frames.append({"frame_index": frame_index, "detections": detections})
        movements = trajectory_analyzer.update_frame(frame_index, detections, fps)
        movement_by_frame[frame_index] = movements
        interactions = analyze_frame(movements, risk_thresholds)
        interaction_by_frame[frame_index] = interactions
        frame_timestamp = frame_index / fps
        last_frame_timestamp = frame_timestamp
        warning_manager.advance_time(frame_timestamp)
        for interaction in interactions:
            warning_update = warning_manager.process_interaction(interaction)
            if (
                warning_update.action in {"created", "updated"}
                and event_callback is not None
            ):
                event_callback("warning", warning_update)
            update = near_miss_detector.process_interaction(interaction)
            if event_callback is not None and update.action in {"created", "updated"}:
                event_callback("near_miss", update)
            if event_callback is not None:
                for closed_event in update.closed_events:
                    event_callback("near_miss_closed", closed_event)
        observed_events = (
            near_miss_detector.get_completed_events()
            + near_miss_detector.get_active_events()
        )
        hotspot_snapshot = hotspot_analyzer.analyze(observed_events)
        writer.write(
            draw_detections(
                frame.copy(),
                detections,
                movements,
                trajectory_analyzer,
                hotspot_snapshot,
                warning_manager.get_active_alerts(),
            )
        )

    try:
        result = process_video_runner(
            source,
            detector,
            sample_every=sample_every,
            max_frames=max_frames,
            frame_callback=annotate,
        )
    except Exception:
        writer.release()
        annotated_path.unlink(missing_ok=True)
        raise
    else:
        writer.release()

    confidence_by_class: dict[str, list[float]] = defaultdict(list)
    track_frames: dict[int, list[int]] = defaultdict(list)
    duplicate_candidates: list[tuple[int, Any, Any, float]] = []
    for frame in all_frames:
        frame_detections = frame["detections"]
        for detection in frame_detections:
            confidence_by_class[detection["class_name"]].append(detection["confidence"])
            if detection["track_id"] is not None:
                track_frames[detection["track_id"]].append(frame["frame_index"])
        for index, first in enumerate(frame_detections):
            for second in frame_detections[index + 1 :]:
                if first["class_name"] == second["class_name"]:
                    overlap = intersection_over_union(
                        first["bounding_box"], second["bounding_box"]
                    )
                    if overlap >= 0.5:
                        duplicate_candidates.append(
                            (
                                frame["frame_index"],
                                first["track_id"],
                                second["track_id"],
                                overlap,
                            )
                        )

    try:
        near_miss_detector.finalize()
        candidate_event_records = [
            event.as_dict() for event in near_miss_detector.get_completed_events()
        ]
        hotspot_summary = hotspot_analyzer.analyze(
            near_miss_detector.get_completed_events()
        )
        warning_manager.finalize(last_frame_timestamp)
        warning_summary = warning_manager.summary()
        interaction_records = [
            interaction
            for frame_interactions in interaction_by_frame.values()
            for interaction in frame_interactions
        ]
        report = build_report(
            video_filename=source.name,
            video_dimensions=(width, height),
            fps=fps,
            total_frames=total_frames,
            processed_frames=result["frames_processed"],
            video_duration_seconds=total_frames / fps,
            detections_by_class=result["detections_by_class"],
            detection_records=result["frames"],
            interaction_records=interaction_records,
            candidate_events=candidate_event_records,
            hotspot_summary=hotspot_summary,
            warning_summary=warning_summary,
            processing_status="completed",
        )
        report_paths = write_reports(
            report,
            output_directory_path,
            source.stem,
            source_path=source,
        )
    except Exception:
        for path in output_paths:
            path.unlink(missing_ok=True)
        raise
    trajectory_examples = {
        (movement["class_name"], movement["track_id"]): movement
        for movements in movement_by_frame.values()
        for movement in movements
        if movement["velocity_pixels_per_second"] is not None
    }
    trajectory_trails = {
        key: [point.as_dict() for point in points]
        for key, points in trajectory_analyzer.trail_points.items()
    }
    latest_interactions = {
        (interaction["pedestrian_track_id"], interaction["vehicle_track_id"]): interaction
        for interactions in interaction_by_frame.values()
        for interaction in interactions
    }
    return PipelineResult(
        video_path=source,
        output_directory=output_directory_path,
        annotated_video_path=annotated_path,
        report_paths=report_paths,
        video_dimensions=(width, height),
        fps=fps,
        total_frames=total_frames,
        result=result,
        movement_by_frame=movement_by_frame,
        interaction_by_frame=interaction_by_frame,
        candidate_events=candidate_event_records,
        hotspot_summary=hotspot_summary,
        warning_summary=warning_summary,
        report=report,
        box_violations=box_violations,
        confidence_by_class=dict(confidence_by_class),
        track_frames=dict(track_frames),
        duplicate_candidates=duplicate_candidates,
        trajectory_examples=trajectory_examples,
        trajectory_trails=trajectory_trails,
        latest_interactions=latest_interactions,
    )
