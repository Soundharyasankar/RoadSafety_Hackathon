from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.analysis_job_manager import (
    AnalysisJobManager,
    InvalidJobTransition,
    ManagerClosedError,
    QueueFullError,
    UnknownAnalysisJob,
    _compact_trajectory_summary,
)
from app import main


class FakeUpload:
    def __init__(self, filename: str, content: bytes) -> None:
        self.filename = filename
        self.content = content
        self.offset = 0
        self.closed = False

    async def read(self, size: int | None = None) -> bytes:
        if size is None:
            size = len(self.content) - self.offset
        chunk = self.content[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk

    async def close(self) -> None:
        self.closed = True


def fake_report() -> dict:
    return {
        "video_analysis": {
            "video_filename": "generated.mp4",
            "video_width": 640,
            "video_height": 480,
            "fps": 10.0,
            "total_frames": 2,
            "processed_frames": 2,
            "video_duration_seconds": 0.2,
            "analysis_timestamp": "2026-12-19T00:00:00Z",
            "processing_status": "completed",
        },
        "detection_summary": {
            "total_detections": 2,
            "pedestrian_detection_count": 1,
            "vehicle_detection_count": 1,
            "vehicle_class_distribution": {"car": 1},
            "unique_pedestrian_track_ids": [1],
            "unique_vehicle_track_ids": [2],
        },
        "interaction_risk_summary": {
            "total_interaction_observations": 1,
            "risk_counts": {"HIGH": 1, "MEDIUM": 0, "LOW": 0},
            "interaction_pairs": [],
        },
        "near_miss_candidate_events": [],
        "camera_hotspot_summary": {
            "zones": [],
            "ranking": [],
            "highest_risk_zones": [],
            "total_events": 0,
            "zones_without_events": [],
        },
        "warning_alert_summary": {
            "total_alerts": 0,
            "active_alerts": 0,
            "resolved_alerts": 0,
            "alerts_by_risk_level": {"MEDIUM": 0, "HIGH": 0},
            "alerts_by_status": {"ACTIVE": 0, "UPDATED": 0, "RESOLVED": 0},
            "alerts": [],
        },
        "limitations": ["Image-space estimates are not real-world TTC."],
    }


def test_compact_trajectory_summary_bounds_tracks_and_rejects_invalid_points():
    pipeline_result = SimpleNamespace(
        trajectory_trails={
            ("person", 1): [
                {"frame_index": index, "timestamp_seconds": index / 10, "x": 10.0 + index, "y": 20.0}
                for index in range(35)
            ],
            ("car", 2): [
                {"frame_index": 1, "timestamp_seconds": 0.1, "x": float("nan"), "y": 20.0}
            ],
        },
        trajectory_examples={
            ("person", 1): {"direction": "down-right"},
        },
    )

    summary = _compact_trajectory_summary(pipeline_result)

    assert summary["coordinate_space"] == "image-space-pixels"
    assert len(summary["tracks"]) == 1
    assert summary["tracks"][0]["track_id"] == 1
    assert summary["tracks"][0]["direction"] == "down-right"
    assert len(summary["tracks"][0]["points"]) == 30
    assert summary["tracks"][0]["points"][0]["frame_index"] == 5


def successful_pipeline(video_path: Path, output_directory: Path, **_options):
    output_directory.mkdir(parents=True, exist_ok=True)
    json_path = output_directory / "report.json"
    events_path = output_directory / "events.csv"
    zones_path = output_directory / "zones.csv"
    video_output = output_directory / "annotated.mp4"
    json_path.write_text("{}", encoding="utf-8")
    events_path.write_text("event_id\n", encoding="utf-8")
    zones_path.write_text("zone_id\n", encoding="utf-8")
    video_output.write_bytes(b"video")
    return SimpleNamespace(
        report=fake_report(),
        report_paths={
            "json": json_path,
            "candidate_events_csv": events_path,
            "hotspots_csv": zones_path,
        },
        annotated_video_path=video_output,
    )


def wait_for_status(manager: AnalysisJobManager, analysis_id: str, status: str):
    for _ in range(100):
        job = manager.get_job(analysis_id)
        if job.status == status:
            return job
        time.sleep(0.01)
    raise AssertionError(f"job did not reach {status}")


def test_manager_completes_job_and_releases_capacity(tmp_path: Path):
    manager = AnalysisJobManager(
        max_workers=1,
        max_queue_size=0,
        pipeline=successful_pipeline,
    )
    source = tmp_path / "upload.mp4"
    source.write_bytes(b"upload")
    job = manager.create_job("upload.mp4", source, tmp_path / "artifacts")

    manager.submit(job.analysis_id)
    completed = wait_for_status(manager, job.analysis_id, "completed")

    assert completed.completed_at is not None
    assert completed.summary is not None
    assert completed.artifacts.json_report is not None
    assert manager.get_result(job.analysis_id)["detection_summary"]["total_detections"] == 2
    assert not source.exists()


def test_manager_failure_is_sanitized_and_capacity_is_reusable(tmp_path: Path):
    def failing_pipeline(*_args, **_kwargs):
        raise RuntimeError(r"Traceback C:\private\secret.py")

    manager = AnalysisJobManager(
        max_workers=1,
        max_queue_size=0,
        pipeline=failing_pipeline,
    )
    source = tmp_path / "upload.mp4"
    source.write_bytes(b"upload")
    job = manager.create_job("upload.mp4", source, tmp_path / "artifacts")
    manager.submit(job.analysis_id)

    failed = wait_for_status(manager, job.analysis_id, "failed")

    assert failed.error is not None
    assert failed.error.message == "Video analysis failed."
    assert not source.exists()

    next_source = tmp_path / "next.mp4"
    next_source.write_bytes(b"upload")
    next_job = manager.create_job("next.mp4", next_source, tmp_path / "next-artifacts")
    manager.submit(next_job.analysis_id)
    assert wait_for_status(manager, next_job.analysis_id, "failed").status == "failed"


def test_manager_rejects_full_queue_and_invalid_transition(tmp_path: Path):
    started = Event()
    release = Event()

    def blocked_pipeline(*_args, **_kwargs):
        started.set()
        release.wait(timeout=2)
        return successful_pipeline(*_args, **_kwargs)

    manager = AnalysisJobManager(
        max_workers=1,
        max_queue_size=0,
        pipeline=blocked_pipeline,
    )
    first_source = tmp_path / "first.mp4"
    first_source.write_bytes(b"one")
    first = manager.create_job("first.mp4", first_source, tmp_path / "first-output")
    manager.submit(first.analysis_id)
    assert started.wait(timeout=1)

    second_source = tmp_path / "second.mp4"
    second_source.write_bytes(b"two")
    second = manager.create_job("second.mp4", second_source, tmp_path / "second-output")
    with pytest.raises(QueueFullError):
        manager.submit(second.analysis_id)
    with pytest.raises(UnknownAnalysisJob):
        manager.get_job(second.analysis_id)

    release.set()
    wait_for_status(manager, first.analysis_id, "completed")
    with pytest.raises(InvalidJobTransition):
        manager.submit(first.analysis_id)


def test_manager_rejects_artifacts_outside_job_directory(tmp_path: Path):
    outside = tmp_path / "outside.json"

    def unsafe_pipeline(_video_path, output_directory, **_options):
        output_directory.mkdir(parents=True, exist_ok=True)
        outside.write_text("private", encoding="utf-8")
        return SimpleNamespace(
            report=fake_report(),
            report_paths={
                "json": outside,
                "candidate_events_csv": output_directory / "events.csv",
                "hotspots_csv": output_directory / "zones.csv",
            },
            annotated_video_path=output_directory / "annotated.mp4",
        )

    manager = AnalysisJobManager(pipeline=unsafe_pipeline)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    job = manager.create_job("source.mp4", source, tmp_path / "artifacts")
    manager.submit(job.analysis_id)

    failed = wait_for_status(manager, job.analysis_id, "failed")
    assert failed.error is not None
    assert failed.error.message == "Video analysis failed."


@pytest.fixture
def api_context(tmp_path: Path, monkeypatch):
    manager = AnalysisJobManager(
        max_workers=1,
        max_queue_size=1,
        pipeline=successful_pipeline,
    )
    monkeypatch.setattr(main, "analysis_manager", manager)
    monkeypatch.setattr(main, "analysis_upload_directory", tmp_path / "uploads")
    monkeypatch.setattr(main, "analysis_output_directory", tmp_path / "outputs")
    monkeypatch.setattr(main, "analysis_max_upload_bytes", 32)
    yield manager


def create_job(manager: AnalysisJobManager, filename="crossing.mp4", content=b"video-data"):
    response = asyncio.run(
        main.create_analysis_job(FakeUpload(filename, content))
    )
    assert response.status_code == 202
    return json.loads(response.body)["analysis_id"]


def test_upload_status_result_and_download_endpoints(api_context):
    manager = api_context
    analysis_id = create_job(manager)
    completed = wait_for_status(manager, analysis_id, "completed")

    status = main.get_analysis_job(analysis_id)
    result = main.get_analysis_result(analysis_id)
    json_download = main.download_analysis_report(analysis_id, "json")
    csv_download = main.download_analysis_report(analysis_id, "candidate-events-csv")
    video_download = main.download_annotated_video(analysis_id)

    assert status["status"] == "completed"
    assert "path" not in json.dumps(status).lower()
    assert result["result"]["detection_summary"]["total_detections"] == 2
    assert "frames" not in result["result"]
    assert json_download.status_code == 200
    assert json_download.media_type == "application/json"
    assert json_download.filename.endswith(".json")
    assert csv_download.media_type == "text/csv"
    assert video_download.media_type == "video/mp4"
    assert completed.artifacts.annotated_video is not None


def test_upload_validation_unknown_job_and_unsupported_artifacts(api_context):
    _manager = api_context
    with pytest.raises(HTTPException) as invalid:
        asyncio.run(main.create_analysis_job(FakeUpload("video.txt", b"bad")))
    assert invalid.value.status_code == 400
    with pytest.raises(HTTPException) as oversized:
        asyncio.run(main.create_analysis_job(FakeUpload("large.mp4", b"x" * 33)))
    assert oversized.value.status_code == 413
    with pytest.raises(HTTPException) as empty:
        asyncio.run(main.create_analysis_job(FakeUpload("empty.mp4", b"")))
    assert empty.value.status_code == 400
    with pytest.raises(HTTPException) as unknown:
        main.get_analysis_job("unknown")
    assert unknown.value.status_code == 404
    with pytest.raises(HTTPException) as unknown_report:
        main.download_analysis_report("unknown", "json")
    assert unknown_report.value.status_code == 404
    traversal_id = create_job(api_context, r"..\evil.mp4")
    traversal_status = main.get_analysis_job(traversal_id)
    assert traversal_status["original_filename"] == "evil.mp4"


def test_result_before_completion_and_unsupported_report(api_context):
    release = Event()
    started = Event()

    def blocked_pipeline(*args, **kwargs):
        started.set()
        release.wait(timeout=2)
        return successful_pipeline(*args, **kwargs)

    manager = AnalysisJobManager(
        max_workers=1,
        max_queue_size=0,
        pipeline=blocked_pipeline,
    )
    main.analysis_manager = manager
    analysis_id = create_job(manager)
    assert started.wait(timeout=1)
    assert main.get_analysis_job(analysis_id)["status"] == "processing"
    with pytest.raises(HTTPException) as not_ready:
        main.get_analysis_result(analysis_id)
    assert not_ready.value.status_code == 409
    release.set()
    wait_for_status(manager, analysis_id, "completed")
    with pytest.raises(HTTPException) as unsupported:
        main.download_analysis_report(analysis_id, "pdf")
    assert unsupported.value.status_code == 400


def test_missing_artifact_returns_not_found(api_context):
    manager = api_context
    analysis_id = create_job(manager)
    wait_for_status(manager, analysis_id, "completed")
    json_path = manager.get_artifact_path(analysis_id, "json")
    assert json_path is not None
    json_path.unlink()
    with pytest.raises(HTTPException) as missing:
        main.download_analysis_report(analysis_id, "json")
    assert missing.value.status_code == 404


def test_upload_returns_service_unavailable_when_queue_is_full(
    api_context, monkeypatch
):
    started = Event()
    release = Event()

    def blocked_pipeline(*args, **kwargs):
        started.set()
        release.wait(timeout=2)
        return successful_pipeline(*args, **kwargs)

    manager = AnalysisJobManager(
        max_workers=1,
        max_queue_size=0,
        pipeline=blocked_pipeline,
    )
    monkeypatch.setattr(main, "analysis_manager", manager)
    first_id = create_job(manager)
    assert started.wait(timeout=1)
    assert main.get_analysis_job(first_id)["status"] == "processing"
    with pytest.raises(HTTPException) as full:
        asyncio.run(main.create_analysis_job(FakeUpload("second.mp4", b"second")))
    assert full.value.status_code == 503
    release.set()
    assert wait_for_status(manager, first_id, "completed").status == "completed"


def test_shutdown_rejects_new_jobs_and_marks_queued_jobs_failed(tmp_path: Path):
    started = Event()
    release = Event()

    def blocked_pipeline(*args, **kwargs):
        started.set()
        release.wait(timeout=2)
        return successful_pipeline(*args, **kwargs)

    manager = AnalysisJobManager(
        max_workers=1,
        max_queue_size=1,
        pipeline=blocked_pipeline,
    )
    first_source = tmp_path / "first.mp4"
    second_source = tmp_path / "second.mp4"
    first_source.write_bytes(b"one")
    second_source.write_bytes(b"two")
    first = manager.create_job("first.mp4", first_source, tmp_path / "first-output")
    second = manager.create_job("second.mp4", second_source, tmp_path / "second-output")
    manager.submit(first.analysis_id)
    assert started.wait(timeout=1)
    manager.submit(second.analysis_id)
    manager.shutdown(wait=False)

    assert manager.get_job(second.analysis_id).status == "failed"
    with pytest.raises(ManagerClosedError):
        manager.create_job("third.mp4", tmp_path / "third.mp4", tmp_path / "third-output")
    release.set()
    wait_for_status(manager, first.analysis_id, "completed")


def test_existing_endpoint_contracts_remain_unchanged(tmp_path: Path, monkeypatch):
    assert main.health() == {"status": "ok", "model_configured": False}
    risk = main.risk(main.RiskRequest(distance_meters=10, closing_speed_mps=5))
    assert risk["risk"] == "critical"

    monkeypatch.setattr(main, "upload_directory", tmp_path / "legacy-uploads")
    monkeypatch.setattr(main, "detector", object())
    monkeypatch.setattr(
        main,
        "process_video",
        lambda *_args, **_kwargs: {
            "frames_processed": 1,
            "frames_sampled": 1,
            "detections_by_class": {},
            "frames": [],
            "source": "video-derived",
        },
    )
    response = asyncio.run(main.analyze(FakeUpload("legacy.mp4", b"video")))
    assert response["status"] == "processed"
    assert response["source"] == "video-derived"
