from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable

import cv2

from .detection.vehicle_detection import DetectionModelError, VehiclePedestrianDetector


class VideoProcessingError(RuntimeError):
    """Raised when a video cannot be opened or processed."""


def process_video(
    video_path: str | Path,
    detector: VehiclePedestrianDetector,
    sample_every: int = 1,
    max_frames: int | None = None,
    frame_callback: Callable[[int, Any, list[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    path = Path(video_path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoProcessingError(f"unable to open video: {path.name}")
    frames = []
    frame_index = 0
    try:
        while max_frames is None or len(frames) < max_frames:
            read, frame = capture.read()
            if not read:
                break
            if frame_index % max(1, sample_every) == 0:
                detections = detector.detect_frame(frame)
                frames.append({"frame_index": frame_index, "detections": detections})
                if frame_callback is not None:
                    frame_callback(frame_index, frame, detections)
            frame_index += 1
    except Exception as error:
        if isinstance(error, DetectionModelError):
            raise
        if isinstance(error, VideoProcessingError):
            raise
        raise VideoProcessingError(f"video processing failed: {error}") from error
    finally:
        capture.release()
    if frame_index == 0:
        raise VideoProcessingError(f"video contains no readable frames: {path.name}")
    counts = Counter(
        detection["class_name"]
        for frame in frames
        for detection in frame["detections"]
    )
    return {
        "frames_processed": frame_index,
        "frames_sampled": len(frames),
        "detections_by_class": dict(counts),
        "frames": frames,
        "source": "video-derived",
    }
