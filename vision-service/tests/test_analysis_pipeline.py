from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from app.analysis_contract import (
    AnalysisArtifact,
    AnalysisError,
    AnalysisJob,
    AnalysisProgress,
    new_analysis_job,
)
from app.analysis_pipeline import run_analysis


class FakeCapture:
    def __init__(self, _path: str) -> None:
        self.values = {
            3: 640.0,
            4: 480.0,
            5: 10.0,
            7: 2.0,
        }

    def isOpened(self) -> bool:
        return True

    def get(self, property_id: int) -> float:
        return self.values[property_id]

    def release(self) -> None:
        return None


class FakeWriter:
    instances: list["FakeWriter"] = []

    def __init__(self, path: str, *_args: object) -> None:
        self.path = Path(path)
        self.released = False
        self.writes = 0
        self.__class__.instances.append(self)

    def isOpened(self) -> bool:
        return True

    def write(self, _frame: object) -> None:
        self.writes += 1

    def release(self) -> None:
        self.released = True
        self.path.write_bytes(b"annotated-video")


def fake_result(callback):
    detections = [
        {
            "class_id": 0,
            "class_name": "pedestrian",
            "confidence": 0.9,
            "bounding_box": {"x1": 10.0, "y1": 10.0, "x2": 30.0, "y2": 50.0},
            "track_id": 1,
            "source": "video-derived",
        },
        {
            "class_id": 2,
            "class_name": "car",
            "confidence": 0.8,
            "bounding_box": {"x1": 100.0, "y1": 100.0, "x2": 140.0, "y2": 140.0},
            "track_id": 2,
            "source": "video-derived",
        },
    ]
    for frame_index in (0, 1):
        callback(frame_index, np.zeros((480, 640, 3), dtype=np.uint8), detections)
    return {
        "frames_processed": 2,
        "frames_sampled": 2,
        "detections_by_class": {"car": 2, "pedestrian": 2},
        "frames": [
            {"frame_index": 0, "detections": detections},
            {"frame_index": 1, "detections": detections},
        ],
        "source": "video-derived",
    }


@pytest.fixture
def patched_video(monkeypatch):
    import app.analysis_pipeline as pipeline

    FakeWriter.instances.clear()
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(pipeline.cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(pipeline.cv2, "VideoWriter_fourcc", lambda *_: 0)
    return pipeline


def test_contract_contains_safe_future_job_fields():
    job = new_analysis_job("night crossing.mp4")

    assert job.status == "queued"
    assert job.analysis_id
    assert job.original_filename == "night crossing.mp4"
    assert job.created_at.tzinfo is not None
    assert job.artifacts.json_report is None
    assert "path" not in job.model_dump()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: AnalysisJob(
            analysis_id="a",
            status="queued",
            original_filename="x.mp4",
            created_at=datetime.now(),
        ),
        lambda: AnalysisArtifact(
            kind="json-report",
            filename=r"C:\private\report.json",
            media_type="application/json",
        ),
        lambda: AnalysisError(code="processing", message="Traceback C:\\private"),
        lambda: AnalysisProgress(processed_frames=3, total_frames=2),
        lambda: AnalysisJob(
            analysis_id="a",
            status="failed",
            original_filename="x.mp4",
            created_at=datetime.now(timezone.utc),
        ),
        lambda: AnalysisJob(
            analysis_id="a",
            status="completed",
            original_filename="x.mp4",
            created_at=datetime.now(timezone.utc),
        ),
    ],
)
def test_contract_rejects_unsafe_or_inconsistent_values(factory):
    with pytest.raises(ValidationError):
        factory()


def test_contract_serializes_timezone_aware_timestamps_and_safe_filename():
    job = AnalysisJob(
        analysis_id="a",
        status="completed",
        original_filename=r"C:\uploads\night crossing.mp4",
        created_at=datetime(2026, 12, 19, tzinfo=timezone.utc),
        completed_at=datetime(2026, 12, 19, 0, 0, 1, tzinfo=timezone.utc),
    )

    assert job.original_filename == "night crossing.mp4"
    assert '"created_at":"2026-12-19T00:00:00Z"' in job.model_dump_json()


def test_pipeline_executes_and_returns_reports_and_annotation(
    tmp_path: Path, patched_video
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "artifacts"

    pipeline_result = run_analysis(
        source,
        output,
        detector=object(),
        process_video_runner=lambda *args, **kwargs: fake_result(kwargs["frame_callback"]),
    )

    assert pipeline_result.result["frames_processed"] == 2
    assert pipeline_result.video_dimensions == (640, 480)
    assert set(pipeline_result.movement_by_frame) == {0, 1}
    assert pipeline_result.report["schema_version"] == "roadguard.report.v1"
    assert pipeline_result.annotated_video_path.is_file()
    assert all(path.is_file() for path in pipeline_result.report_paths.values())
    assert source.read_bytes() == b"source"
    assert FakeWriter.instances[0].released is True
    assert FakeWriter.instances[0].writes == 2


def test_pipeline_creates_fresh_stage_state_for_consecutive_runs(
    tmp_path: Path, patched_video
):
    first_source = tmp_path / "first.mp4"
    second_source = tmp_path / "second.mp4"
    first_source.write_bytes(b"first")
    second_source.write_bytes(b"second")

    first = run_analysis(
        first_source,
        tmp_path / "first-output",
        detector=object(),
        process_video_runner=lambda *args, **kwargs: fake_result(kwargs["frame_callback"]),
    )
    second = run_analysis(
        second_source,
        tmp_path / "second-output",
        detector=object(),
        process_video_runner=lambda *args, **kwargs: fake_result(kwargs["frame_callback"]),
    )

    assert first.report_paths["json"] != second.report_paths["json"]
    assert first.candidate_events == second.candidate_events
    assert first.warning_summary == second.warning_summary
    assert first_source.read_bytes() == b"first"
    assert second_source.read_bytes() == b"second"


def test_pipeline_releases_annotation_writer_when_processing_fails(
    tmp_path: Path, patched_video
):
    source = tmp_path / "broken.mp4"
    source.write_bytes(b"source")

    def fail(*_args, **_kwargs):
        raise RuntimeError("controlled processing failure")

    with pytest.raises(RuntimeError, match="controlled processing failure"):
        run_analysis(source, tmp_path / "output", detector=object(), process_video_runner=fail)

    assert FakeWriter.instances[0].released is True


def test_pipeline_rejects_invalid_input(tmp_path: Path, patched_video):
    with pytest.raises(ValueError, match="does not exist"):
        run_analysis(tmp_path / "missing.mp4", tmp_path / "output")

    source = tmp_path / "source.txt"
    source.write_text("not a video", encoding="utf-8")
    with pytest.raises(ValueError, match="supported video formats"):
        run_analysis(source, tmp_path / "output")


def test_pipeline_rejects_annotated_path_that_targets_report(
    tmp_path: Path, patched_video
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "output"

    with pytest.raises(ValueError, match="report artifact"):
        run_analysis(
            source,
            output,
            annotated_output_path=output / "source-road-safety-report.json",
        )


def test_pipeline_rejects_existing_outputs_and_cleans_report_failure(
    tmp_path: Path, patched_video, monkeypatch
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "output"
    output.mkdir()
    existing_report = output / "source-road-safety-report.json"
    existing_report.write_text("valid", encoding="utf-8")

    with pytest.raises(ValueError, match="already exists"):
        run_analysis(
            source,
            output,
            detector=object(),
            process_video_runner=lambda *args, **kwargs: fake_result(
                kwargs["frame_callback"]
            ),
        )
    assert existing_report.read_text(encoding="utf-8") == "valid"

    existing_report.unlink()
    import app.analysis_pipeline as pipeline

    monkeypatch.setattr(
        pipeline,
        "write_reports",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("controlled report failure")
        ),
    )
    with pytest.raises(RuntimeError, match="controlled report failure"):
        run_analysis(
            source,
            output,
            detector=object(),
            process_video_runner=lambda *args, **kwargs: fake_result(
                kwargs["frame_callback"]
            ),
        )
    assert not (output / "source-annotated.mp4").exists()
