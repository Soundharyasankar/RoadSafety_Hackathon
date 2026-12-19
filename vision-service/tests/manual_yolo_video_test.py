"""Manual real-video YOLO smoke test.

Run this script directly; it is intentionally not a pytest test function.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

# Allow direct execution from the vision-service directory without installing
# the service as a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.detection.vehicle_detection import DetectionModelError, VehiclePedestrianDetector
from app.interaction_analysis import RiskThresholds, analyze_frame
from app.hotspot_analytics import HotspotAnalyzer, HotspotConfig
from app.movement_analysis import TrajectoryAnalyzer
from app.near_miss_detection import NearMissConfig, NearMissEventDetector
from app.report_generation import build_report, write_reports
from app.video_processing import VideoProcessingError, process_video
from app.warning_system import WarningAlert, WarningConfig, WarningManager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real YOLO + ByteTrack inference on a local video.")
    parser.add_argument("video", type=Path, help="Path to an MP4, AVI, MOV, or MKV file")
    parser.add_argument("--model", type=Path, default=None, help="Optional local YOLO weights path")
    parser.add_argument("--sample-every", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional maximum number of frames to read")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Annotated MP4 output path (default: <video-stem>-annotated.mp4)",
    )
    parser.add_argument("--trail-points", type=int, default=30, help="Recent center points to draw per track")
    parser.add_argument(
        "--smoothing-alpha",
        type=float,
        default=0.35,
        help="EMA alpha for smoothed pixel velocity (1 uses raw velocity)",
    )
    parser.add_argument("--prediction-horizon", type=float, default=2.0, help="Image-space projection horizon in seconds")
    parser.add_argument("--conflict-distance", type=float, default=80.0, help="Projected conflict radius in pixels")
    parser.add_argument(
        "--event-gap-tolerance",
        type=float,
        default=0.5,
        help="Seconds of missing observations tolerated within one candidate event",
    )
    parser.add_argument("--hotspot-rows", type=int, default=3, help="Camera hotspot grid rows")
    parser.add_argument("--hotspot-columns", type=int, default=3, help="Camera hotspot grid columns")
    parser.add_argument(
        "--hotspot-medium-events",
        type=int,
        default=2,
        help="Candidate events needed for MEDIUM hotspot severity",
    )
    parser.add_argument(
        "--hotspot-high-events",
        type=int,
        default=4,
        help="Candidate events needed for HIGH hotspot severity",
    )
    parser.add_argument(
        "--alert-resolution-timeout",
        type=float,
        default=0.5,
        help="Seconds without a qualifying interaction before an alert resolves",
    )
    parser.add_argument(
        "--alert-cooldown",
        type=float,
        default=0.5,
        help="Seconds after resolution during which a repeated alert is suppressed",
    )
    parser.add_argument(
        "--report-output-dir",
        type=Path,
        default=None,
        help="Directory for JSON and CSV reports (default: <video-directory>\\reports)",
    )
    return parser.parse_args()


def intersection_over_union(first: dict[str, float], second: dict[str, float]) -> float:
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
            label = f"{zone['zone_id']} events={zone['event_count']}"
            cv2.putText(
                frame,
                label,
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
                int(
                    (
                        alert.pedestrian_position["x"]
                        + alert.vehicle_position["x"]
                    )
                    / 2
                ),
                int(
                    (
                        alert.pedestrian_position["y"]
                        + alert.vehicle_position["y"]
                    )
                    / 2
                ),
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
        center = movement_by_track.get((detection["class_name"], detection["track_id"]), {}).get("current_center")
        if center:
            center_point = (int(center["x"]), int(center["y"]))
            cv2.circle(frame, center_point, 7, (255, 255, 0), -1)
            movement = movement_by_track[(detection["class_name"], detection["track_id"])]
            previous = movement.get("previous_center")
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
        text_origin = (start[0], max(20, start[1] - 8))
        cv2.putText(frame, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"ERROR: video file does not exist: {args.video}", file=sys.stderr)
        return 2
    if args.video.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        print("ERROR: supported video formats are mp4, avi, mov, and mkv", file=sys.stderr)
        return 2
    if args.sample_every < 1:
        print("ERROR: --sample-every must be at least 1", file=sys.stderr)
        return 2
    if args.max_frames is not None and args.max_frames < 1:
        print("ERROR: --max-frames must be at least 1", file=sys.stderr)
        return 2
    if args.trail_points < 1:
        print("ERROR: --trail-points must be at least 1", file=sys.stderr)
        return 2
    if not 0 < args.smoothing_alpha <= 1:
        print("ERROR: --smoothing-alpha must be greater than 0 and at most 1", file=sys.stderr)
        return 2
    try:
        risk_thresholds = RiskThresholds(
            prediction_horizon_seconds=args.prediction_horizon,
            conflict_distance_pixels=args.conflict_distance,
        )
    except ValueError as error:
        print(f"ERROR: invalid interaction-analysis configuration: {error}", file=sys.stderr)
        return 2
    try:
        near_miss_config = NearMissConfig(
            event_gap_tolerance_seconds=args.event_gap_tolerance
        )
    except ValueError as error:
        print(f"ERROR: invalid near-miss configuration: {error}", file=sys.stderr)
        return 2
    try:
        hotspot_config = HotspotConfig(
            rows=args.hotspot_rows,
            columns=args.hotspot_columns,
            medium_event_count=args.hotspot_medium_events,
            high_event_count=args.hotspot_high_events,
        )
    except ValueError as error:
        print(f"ERROR: invalid hotspot configuration: {error}", file=sys.stderr)
        return 2
    try:
        warning_config = WarningConfig(
            resolution_timeout_seconds=args.alert_resolution_timeout,
            cooldown_seconds=args.alert_cooldown,
        )
    except ValueError as error:
        print(f"ERROR: invalid warning configuration: {error}", file=sys.stderr)
        return 2

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        capture.release()
        print(f"ERROR: unable to open video: {args.video}", file=sys.stderr)
        return 1
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if width < 1 or height < 1 or fps <= 0:
        print("ERROR: video metadata is invalid", file=sys.stderr)
        return 1
    output_path = args.output or args.video.with_name(f"{args.video.stem}-annotated.mp4")
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        print(f"ERROR: unable to create annotated output: {output_path}", file=sys.stderr)
        return 1

    model_path = args.model or (Path(os.environ["MODEL_PATH"]) if os.getenv("MODEL_PATH") else None)
    if model_path:
        print(f"Configured model: {model_path} (exists={model_path.is_file()})")
        if not model_path.is_file():
            print("ERROR: configured model weights do not exist", file=sys.stderr)
            return 2
    else:
        print("No MODEL_PATH supplied; Ultralytics will load/download yolo11n.pt.")

    try:
        import torch

        print(f"PyTorch device: {'CUDA available' if torch.cuda.is_available() else 'CPU'}")
    except ImportError:
        print("PyTorch device status unavailable before model load.")

    try:
        detector = VehiclePedestrianDetector(model_path=str(model_path) if model_path else None)
        print(f"Loaded YOLO model: {getattr(detector.model, 'model_name', type(detector.model).__name__)}")

        box_violations = []
        all_frames: list[dict[str, Any]] = []
        movement_by_frame: dict[int, list[dict[str, Any]]] = {}
        interaction_by_frame: dict[int, list[dict[str, Any]]] = {}
        trajectory_analyzer = TrajectoryAnalyzer(
            max_history_points=args.trail_points,
            smoothing_alpha=args.smoothing_alpha,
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
                if warning_update.action in {"created", "updated"}:
                    print(
                        f"Warning {warning_update.action} "
                        f"alert={warning_update.alert.alert_id} "
                        f"risk={warning_update.alert.risk_level} "
                        f"pair=P{warning_update.alert.pedestrian_track_id}/"
                        f"V{warning_update.alert.vehicle_track_id}"
                    )
                update = near_miss_detector.process_interaction(interaction)
                if update.action == "created":
                    print(
                        f"Near-miss candidate created event={update.event.event_id} "
                        f"pedestrian={update.event.pedestrian_track_id} "
                        f"vehicle={update.event.vehicle_track_id} "
                        f"timestamp={update.event.last_observed_timestamp:.3f} "
                        f"min_time_to_conflict={update.event.minimum_estimated_time_to_conflict:.3f}"
                    )
                elif update.action == "updated":
                    print(
                        f"Near-miss candidate updated event={update.event.event_id} "
                        f"observations={update.event.observation_count} "
                        f"timestamp={update.event.last_observed_timestamp:.3f} "
                        f"min_time_to_conflict={update.event.minimum_estimated_time_to_conflict:.3f}"
                    )
                for closed in update.closed_events:
                    print(
                        f"Near-miss candidate closed event={closed.event_id} "
                        f"duration={closed.duration_seconds:.3f}s"
                    )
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

        result = process_video(
            args.video,
            detector,
            sample_every=args.sample_every,
            max_frames=args.max_frames,
            frame_callback=annotate,
        )
    except DetectionModelError as error:
        writer.release()
        print(f"ERROR: YOLO model or inference failed: {error}", file=sys.stderr)
        return 1
    except VideoProcessingError as error:
        writer.release()
        print(f"ERROR: video processing failed: {error}", file=sys.stderr)
        return 1
    finally:
        writer.release()

    confidence_by_class: dict[str, list[float]] = defaultdict(list)
    track_frames: dict[int, list[int]] = defaultdict(list)
    duplicate_candidates = []
    for frame in all_frames:
        frame_detections = frame["detections"]
        for detection in frame_detections:
            confidence_by_class[detection["class_name"]].append(detection["confidence"])
            if detection["track_id"] is not None:
                track_frames[detection["track_id"]].append(frame["frame_index"])
        for index, first in enumerate(frame_detections):
            for second in frame_detections[index + 1:]:
                if first["class_name"] == second["class_name"]:
                    overlap = intersection_over_union(first["bounding_box"], second["bounding_box"])
                    if overlap >= 0.5:
                        duplicate_candidates.append(
                            (frame["frame_index"], first["track_id"], second["track_id"], overlap)
                        )

    print(f"Video dimensions: {width}x{height} ({'portrait' if height > width else 'landscape' if width > height else 'square'})")
    print(f"FPS: {fps:.3f}")
    print(f"Total frames: {total_frames}")
    print(f"Duration seconds: {total_frames / fps:.3f}")
    print(f"Frames processed: {result['frames_processed']}")
    print(f"Frames sampled: {result['frames_sampled']}")
    print(f"Detections by class: {result['detections_by_class']}")
    print(f"Annotated output: {output_path}")
    print(f"Bounding-box violations: {len(box_violations)}")
    for class_name, values in confidence_by_class.items():
        print(
            f"{class_name} confidence range: "
            f"{min(values):.3f}-{max(values):.3f}"
        )
    repeated_tracks = {
        track_id: frames for track_id, frames in track_frames.items() if len(frames) > 1
    }
    print(f"Unique track IDs: {len(track_frames)}")
    print(f"Repeated track IDs: {len(repeated_tracks)}")
    print(f"High-overlap same-class pairs: {duplicate_candidates[:10]}")
    for track_id, frames in sorted(repeated_tracks.items()):
        gaps = [later - earlier for earlier, later in zip(frames, frames[1:]) if later - earlier > args.sample_every]
        if gaps:
            print(f"Track {track_id} reappeared after frame gaps: {gaps[:10]}")
    trajectory_examples: dict[tuple[str, int], dict[str, Any]] = {}
    for movements in movement_by_frame.values():
        for movement in movements:
            if movement["velocity_pixels_per_second"] is not None:
                trajectory_examples[(movement["class_name"], movement["track_id"])] = movement
    print(f"Trajectories with movement observations: {len(trajectory_examples)}")
    for key, movement in sorted(trajectory_examples.items()):
        print(
            f"Trajectory {key}: direction={movement['direction']} "
            f"displacement_px={movement['pixel_displacement']:.2f} "
            f"raw_velocity_px_per_sec={movement['velocity_pixels_per_second']:.2f} "
            f"smoothed_velocity_px_per_sec={movement['smoothed_velocity_pixels_per_second']:.2f} "
            f"elapsed_sec={movement['elapsed_seconds']:.3f}"
        )
    latest_interactions: dict[tuple[int, int], dict[str, Any]] = {}
    for interactions in interaction_by_frame.values():
        for interaction in interactions:
            latest_interactions[
                (interaction["pedestrian_track_id"], interaction["vehicle_track_id"])
            ] = interaction
    print(f"Pedestrian-vehicle interaction pairs: {len(latest_interactions)}")
    for interaction in sorted(
        latest_interactions.values(),
        key=lambda item: (item["pedestrian_track_id"], item["vehicle_track_id"]),
    ):
        print(
            f"Interaction pedestrian={interaction['pedestrian_track_id']} "
            f"vehicle={interaction['vehicle_track_id']} "
            f"status={interaction['interaction_status']} "
            f"conflict={interaction['trajectory_conflict']} "
            f"time_to_conflict={interaction['estimated_time_to_conflict']} "
            f"risk={interaction['risk_level']}"
        )
    completed_events = near_miss_detector.finalize()
    for event in completed_events:
        print(
            f"Near-miss candidate finalized event={event.event_id} "
            f"status={event.event_status} observations={event.observation_count} "
            f"duration={event.duration_seconds:.3f}s"
        )
    event_summary = near_miss_detector.summary()
    print(
        f"Near-miss candidate summary: total={event_summary['total_events']} "
        f"active={event_summary['active_events']} "
        f"closed={event_summary['closed_events']} "
        f"by_vehicle_class={event_summary['events_by_vehicle_class']} "
        f"by_risk={event_summary['events_by_risk_level']}"
    )
    hotspot_summary = hotspot_analyzer.analyze(near_miss_detector.get_completed_events())
    print(
        f"Hotspot summary: total_events={hotspot_summary['total_events']} "
        f"highest_risk_zones={hotspot_summary['highest_risk_zones']} "
        f"zones_without_events={hotspot_summary['zones_without_events']}"
    )
    for zone in hotspot_summary["ranking"]:
        print(
            f"Hotspot {zone['zone_id']} events={zone['event_count']} "
            f"severity={zone['severity']} "
            f"pedestrians={zone['pedestrian_track_count']} "
            f"vehicles={zone['vehicle_track_count']}"
        )
    warning_manager.finalize(last_frame_timestamp)
    warning_summary = warning_manager.summary()
    print(
        f"Warning summary: total={warning_summary['total_alerts']} "
        f"active={warning_summary['active_alerts']} "
        f"resolved={warning_summary['resolved_alerts']} "
        f"by_risk={warning_summary['alerts_by_risk_level']}"
    )
    interaction_records = [
        interaction
        for frame_interactions in interaction_by_frame.values()
        for interaction in frame_interactions
    ]
    report = build_report(
        video_filename=args.video.name,
        video_dimensions=(width, height),
        fps=fps,
        total_frames=total_frames,
        processed_frames=result["frames_processed"],
        video_duration_seconds=total_frames / fps,
        detections_by_class=result["detections_by_class"],
        detection_records=result["frames"],
        interaction_records=interaction_records,
        candidate_events=near_miss_detector.get_completed_events(),
        hotspot_summary=hotspot_summary,
        warning_summary=warning_summary,
        processing_status="completed",
    )
    report_paths = write_reports(
        report,
        args.report_output_dir or args.video.parent / "reports",
        args.video.stem,
        source_path=args.video,
    )
    print(
        f"Reports: json={report_paths['json']} "
        f"candidate_events_csv={report_paths['candidate_events_csv']} "
        f"hotspots_csv={report_paths['hotspots_csv']}"
    )
    for frame in result["frames"]:
        for detection in frame["detections"]:
            print(
                f"frame={frame['frame_index']} class={detection['class_name']} "
                f"confidence={detection['confidence']:.3f} "
                f"box={detection['bounding_box']} track_id={detection['track_id']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
