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
from app.video_processing import VideoProcessingError, process_video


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


def draw_detections(frame: Any, detections: list[dict[str, Any]]) -> Any:
    for detection in detections:
        box = detection["bounding_box"]
        start = (int(box["x1"]), int(box["y1"]))
        end = (int(box["x2"]), int(box["y2"]))
        color = (0, 0, 255) if detection["class_name"] == "pedestrian" else (0, 200, 0)
        cv2.rectangle(frame, start, end, color, 2)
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

        def annotate(frame_index: int, frame: Any, detections: list[dict[str, Any]]) -> None:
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
            writer.write(draw_detections(frame.copy(), detections))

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
