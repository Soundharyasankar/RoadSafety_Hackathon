from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

SUPPORTED_CLASSES = {
    0: "pedestrian",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
class DetectionModelError(RuntimeError):
    """Raised when the configured YOLO model cannot be loaded or used."""


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bounding_box: tuple[float, float, float, float]
    track_id: int | None = None
    source: str = "video-derived"

    def as_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bounding_box": {
                "x1": self.bounding_box[0],
                "y1": self.bounding_box[1],
                "x2": self.bounding_box[2],
                "y2": self.bounding_box[3],
            },
            "track_id": self.track_id,
            "source": self.source,
        }


def _scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def normalize_detection(
    class_id: Any,
    confidence: Any,
    coordinates: Any,
    track_id: Any = None,
    class_names: dict[int, str] | list[str] | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> dict[str, Any] | None:
    """Convert one Ultralytics box into a JSON-compatible supported detection."""
    normalized_id = int(_scalar(class_id))
    class_name = SUPPORTED_CLASSES.get(normalized_id)
    if class_name is None:
        return None
    values = [_scalar(value) for value in coordinates]
    if len(values) != 4:
        raise ValueError("a bounding box must contain four coordinates")
    if not all(isfinite(float(value)) for value in values):
        return None
    x1, y1, x2, y2 = (float(value) for value in values)
    if frame_width is not None and frame_height is not None:
        x1 = min(max(x1, 0.0), float(frame_width))
        y1 = min(max(y1, 0.0), float(frame_height))
        x2 = min(max(x2, 0.0), float(frame_width))
        y2 = min(max(y2, 0.0), float(frame_height))
    if x2 <= x1 or y2 <= y1:
        return None
    detection = Detection(
        class_id=normalized_id,
        class_name=class_name,
        confidence=float(_scalar(confidence)),
        bounding_box=(x1, y1, x2, y2),
        track_id=None if track_id is None else int(_scalar(track_id)),
    )
    return detection.as_dict()


class VehiclePedestrianDetector:
    """YOLO detector for road users, using Ultralytics ByteTrack persistence."""

    def __init__(
        self,
        model_path: str | None = None,
        confidence: float = 0.35,
        tracker: str = "bytetrack.yaml",
        model: Any | None = None,
    ) -> None:
        self.confidence = confidence
        self.tracker = tracker
        self.model = model or self._load_model(model_path)

    @staticmethod
    def _load_model(model_path: str | None) -> Any:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise DetectionModelError("ultralytics is not installed") from error
        try:
            return YOLO(model_path or "yolo11n.pt")
        except Exception as error:
            raise DetectionModelError(f"unable to load YOLO model: {error}") from error

    def detect_frame(self, frame: Any, track: bool = True) -> list[dict[str, Any]]:
        try:
            kwargs = {"source": frame, "conf": self.confidence, "verbose": False}
            if track:
                kwargs.update({"persist": True, "tracker": self.tracker})
                results = self.model.track(**kwargs)
            else:
                results = self.model.predict(**kwargs)
        except Exception as error:
            raise DetectionModelError(f"YOLO frame processing failed: {error}") from error
        frame_height, frame_width = frame.shape[:2]
        return detections_from_result(
            results[0] if results else None,
            frame_width=frame_width,
            frame_height=frame_height,
        )


def detections_from_result(
    result: Any,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> list[dict[str, Any]]:
    if result is None or getattr(result, "boxes", None) is None:
        return []
    boxes = result.boxes
    class_values = boxes.cls.tolist() if hasattr(boxes.cls, "tolist") else boxes.cls
    confidence_values = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else boxes.conf
    coordinates = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else boxes.xyxy
    track_values = None
    if getattr(boxes, "id", None) is not None:
        track_values = boxes.id.tolist() if hasattr(boxes.id, "tolist") else boxes.id
    detections = []
    for index, (class_id, confidence, box) in enumerate(zip(class_values, confidence_values, coordinates)):
        track_id = track_values[index] if track_values is not None else None
        detection = normalize_detection(
            class_id,
            confidence,
            box,
            track_id,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if detection is not None:
            detections.append(detection)
    return detections
