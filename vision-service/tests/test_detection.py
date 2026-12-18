from types import SimpleNamespace

from app.detection.vehicle_detection import (
    VehiclePedestrianDetector,
    detections_from_result,
    normalize_detection,
)


def test_normalize_detection_returns_json_compatible_car():
    result = normalize_detection(2, 0.91, [1, 2, 30, 40], 7)
    assert result == {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.91,
        "bounding_box": {"x1": 1.0, "y1": 2.0, "x2": 30.0, "y2": 40.0},
        "track_id": 7,
        "source": "video-derived",
    }


def test_unsupported_coco_class_is_filtered():
    assert normalize_detection(16, 0.99, [0, 0, 1, 1]) is None


def test_result_extracts_supported_boxes_and_track_ids():
    boxes = SimpleNamespace(
        cls=[0, 2, 16],
        conf=[0.8, 0.9, 0.99],
        xyxy=[[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 1, 1]],
        id=[11, 12, 13],
    )
    result = SimpleNamespace(boxes=boxes, names={0: "person", 2: "car", 16: "bird"})
    detections = detections_from_result(result)
    assert [item["class_name"] for item in detections] == ["pedestrian", "car"]
    assert [item["track_id"] for item in detections] == [11, 12]


def test_detector_uses_mocked_model_and_bytetrack():
    boxes = SimpleNamespace(
        cls=[0], conf=[0.8], xyxy=[[1, 2, 3, 4]], id=[11]
    )
    model_result = SimpleNamespace(boxes=boxes, names={0: "person"})

    class FakeModel:
        def track(self, **kwargs):
            assert kwargs["tracker"] == "bytetrack.yaml"
            assert kwargs["persist"] is True
            return [model_result]

    detections = VehiclePedestrianDetector(model=FakeModel()).detect_frame(object())
    assert detections[0]["class_name"] == "pedestrian"
