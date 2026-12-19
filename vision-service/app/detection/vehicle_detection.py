from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SUPPORTED_CLASSES = {
    0: "pedestrian",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
CLASS_NAME_ALIASES = {
    "person": "pedestrian",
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
) -> dict[str, Any] | None:
    """Convert one Ultralytics box into a JSON-compatible supported detection."""
    normalized_id = int(_scalar(class_id))
    class_name = SUPPORTED_CLASSES.get(normalized_id)
    if class_name is None:
        return None
    if class_names and normalized_id in SUPPORTED_CLASSES:
        configured_name = class_names[normalized_id] if isinstance(class_names, dict) else class_names[normalized_id]
        if configured_name:
            configured_name = str(configured_name).lower()
            class_name = CLASS_NAME_ALIASES.get(configured_name, configured_name)
    values = [_scalar(value) for value in coordinates]
    if len(values) != 4:
        raise ValueError("a bounding box must contain four coordinates")
    detection = Detection(
        class_id=normalized_id,
        class_name=class_name,
        confidence=float(_scalar(confidence)),
        bounding_box=tuple(float(value) for value in values),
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
        return detections_from_result(results[0] if results else None)


def detections_from_result(result: Any) -> list[dict[str, Any]]:
    if result is None or getattr(result, "boxes", None) is None:
        return []
    boxes = result.boxes
    class_values = boxes.cls.tolist() if hasattr(boxes.cls, "tolist") else boxes.cls
    confidence_values = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else boxes.conf
    coordinates = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else boxes.xyxy
    track_values = None
    if getattr(boxes, "id", None) is not None:
        track_values = boxes.id.tolist() if hasattr(boxes.id, "tolist") else boxes.id
    names = getattr(result, "names", None)
    detections = []
    for index, (class_id, confidence, box) in enumerate(zip(class_values, confidence_values, coordinates)):
        track_id = track_values[index] if track_values is not None else None
        detection = normalize_detection(class_id, confidence, box, track_id, names)
        if detection is not None:
            detections.append(detection)
    return detections
