"""Manual real-video YOLO smoke test.

Run this script directly; it is intentionally not a pytest test function.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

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
    return parser.parse_args()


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
        result = process_video(
            args.video,
            detector,
            sample_every=args.sample_every,
            max_frames=args.max_frames,
        )
    except DetectionModelError as error:
        print(f"ERROR: YOLO model or inference failed: {error}", file=sys.stderr)
        return 1
    except VideoProcessingError as error:
        print(f"ERROR: video processing failed: {error}", file=sys.stderr)
        return 1

    print(f"Frames processed: {result['frames_processed']}")
    print(f"Frames sampled: {result['frames_sampled']}")
    print(f"Detections by class: {result['detections_by_class']}")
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
