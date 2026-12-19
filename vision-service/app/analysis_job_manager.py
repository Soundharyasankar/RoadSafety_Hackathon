"""Bounded in-process execution and state management for analysis jobs."""

from __future__ import annotations

import shutil
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Any, Callable

from .analysis_contract import (
    AnalysisArtifact,
    AnalysisArtifacts,
    AnalysisError,
    AnalysisJob,
    AnalysisSummary,
    new_analysis_job,
)
from .analysis_pipeline import PipelineResult, run_analysis


class AnalysisJobError(RuntimeError):
    """Base class for safe analysis-job manager errors."""


class UnknownAnalysisJob(AnalysisJobError):
    pass


class QueueFullError(AnalysisJobError):
    pass


class ManagerClosedError(AnalysisJobError):
    pass


class InvalidJobTransition(AnalysisJobError):
    pass


class _JobRecord:
    def __init__(
        self,
        job: AnalysisJob,
        video_path: Path,
        output_directory: Path,
    ) -> None:
        self.job = job
        self.video_path = video_path
        self.output_directory = output_directory
        self.result: dict[str, Any] | None = None
        self.artifact_paths: dict[str, Path] = {}
        self.future: Future[None] | None = None


class AnalysisJobManager:
    """Stores in-memory jobs and executes a bounded number of analyses."""

    _TRANSITIONS = {
        "queued": {"processing", "failed"},
        "processing": {"completed", "failed"},
        "completed": set(),
        "failed": set(),
    }

    def __init__(
        self,
        *,
        max_workers: int = 1,
        max_queue_size: int = 2,
        pipeline: Callable[..., PipelineResult] = run_analysis,
    ) -> None:
        if max_workers < 1 or max_queue_size < 0:
            raise ValueError("worker and queue limits must be valid positive values")
        self.max_workers = max_workers
        self.max_queue_size = max_queue_size
        self._capacity = BoundedSemaphore(max_workers + max_queue_size)
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="roadguard-analysis",
        )
        self._pipeline = pipeline
        self._jobs: dict[str, _JobRecord] = {}
        self._lock = Lock()
        self._closed = False

    def create_job(
        self,
        original_filename: str,
        video_path: str | Path,
        output_directory: str | Path,
    ) -> AnalysisJob:
        with self._lock:
            if self._closed:
                raise ManagerClosedError("analysis job manager is shut down")
        job = new_analysis_job(original_filename)
        record = _JobRecord(job, Path(video_path), Path(output_directory))
        with self._lock:
            self._jobs[job.analysis_id] = record
        return job

    def remove_job(self, analysis_id: str) -> None:
        with self._lock:
            record = self._jobs.get(analysis_id)
            if record is None:
                raise UnknownAnalysisJob(analysis_id)
            if record.job.status != "queued":
                raise InvalidJobTransition("only queued jobs can be removed")
            del self._jobs[analysis_id]

    def submit(self, analysis_id: str, **pipeline_options: Any) -> AnalysisJob:
        with self._lock:
            if self._closed:
                raise ManagerClosedError("analysis job manager is shut down")
        if not self._capacity.acquire(blocking=False):
            with self._lock:
                self._jobs.pop(analysis_id, None)
            raise QueueFullError("analysis queue is full")
        with self._lock:
            try:
                record = self._record_locked(analysis_id)
            except UnknownAnalysisJob:
                self._capacity.release()
                raise
            if record.job.status != "queued":
                self._capacity.release()
                raise InvalidJobTransition("only queued jobs can be submitted")
            try:
                record.future = self._executor.submit(
                    self._run_job,
                    record,
                    pipeline_options,
                )
            except Exception:
                self._capacity.release()
                self._jobs.pop(analysis_id, None)
                raise
            return record.job.model_copy(deep=True)

    def shutdown(self, *, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for record in self._jobs.values():
                if record.job.status == "queued":
                    record.job.error = AnalysisError(
                        code="manager_shutdown",
                        message="Analysis service is shutting down.",
                    )
                    self._transition_locked(record, "failed")
                    record.video_path.unlink(missing_ok=True)
                    shutil.rmtree(record.output_directory, ignore_errors=True)
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def get_job(self, analysis_id: str) -> AnalysisJob:
        with self._lock:
            return self._record_locked(analysis_id).job.model_copy(deep=True)

    def get_result(self, analysis_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._record_locked(analysis_id)
            return None if record.result is None else _copy_result(record.result)

    def get_artifact_path(self, analysis_id: str, artifact_type: str) -> Path | None:
        with self._lock:
            record = self._record_locked(analysis_id)
            path = record.artifact_paths.get(artifact_type)
            return None if path is None else Path(path)

    def _record_locked(self, analysis_id: str) -> _JobRecord:
        record = self._jobs.get(analysis_id)
        if record is None:
            raise UnknownAnalysisJob(analysis_id)
        return record

    def _transition_locked(self, record: _JobRecord, status: str) -> None:
        current = record.job.status
        if status not in self._TRANSITIONS[current]:
            raise InvalidJobTransition(f"{current} cannot transition to {status}")
        record.job.status = status
        if status == "completed":
            record.job.completed_at = datetime.now(timezone.utc)

    def _run_job(
        self,
        record: _JobRecord,
        pipeline_options: dict[str, Any],
    ) -> None:
        try:
            with self._lock:
                self._transition_locked(record, "processing")
            pipeline_result = self._pipeline(
                record.video_path,
                record.output_directory,
                **pipeline_options,
            )
            record.video_path.unlink(missing_ok=True)
            artifact_paths = {
                "json": pipeline_result.report_paths["json"],
                "candidate-events-csv": pipeline_result.report_paths[
                    "candidate_events_csv"
                ],
                "hotspot-zones-csv": pipeline_result.report_paths["hotspots_csv"],
                "annotated-video": pipeline_result.annotated_video_path,
            }
            if any(
                not _is_owned_path(path, record.output_directory)
                for path in artifact_paths.values()
            ):
                raise AnalysisJobError("pipeline returned an unsafe artifact path")
            with self._lock:
                record.result = _compact_result(pipeline_result)
                record.artifact_paths = artifact_paths
                record.job.summary = _summary_from_report(pipeline_result.report)
                record.job.artifacts = _artifacts_from_paths(record.artifact_paths)
                self._transition_locked(record, "completed")
        except Exception:
            record.video_path.unlink(missing_ok=True)
            shutil.rmtree(record.output_directory, ignore_errors=True)
            with self._lock:
                if record.job.status in {"queued", "processing"}:
                    record.job.error = AnalysisError(
                        code="analysis_failed",
                        message="Video analysis failed.",
                    )
                    self._transition_locked(record, "failed")
        finally:
            self._capacity.release()


def _summary_from_report(report: dict[str, Any]) -> AnalysisSummary:
    video = report["video_analysis"]
    detection = report["detection_summary"]
    interactions = report["interaction_risk_summary"]
    hotspots = report["camera_hotspot_summary"]
    warnings = report["warning_alert_summary"]
    return AnalysisSummary(
        frames_processed=video["processed_frames"],
        detections_total=detection["total_detections"],
        pedestrian_detection_count=detection["pedestrian_detection_count"],
        vehicle_detection_count=detection["vehicle_detection_count"],
        interaction_observations=interactions["total_interaction_observations"],
        near_miss_candidate_events=len(report["near_miss_candidate_events"]),
        warning_alerts=warnings["total_alerts"],
        hotspot_zones=len(hotspots["zones"]),
    )


def _is_owned_path(path: str | Path, output_directory: Path) -> bool:
    try:
        Path(path).resolve().relative_to(output_directory.resolve())
    except ValueError:
        return False
    return True


def _artifacts_from_paths(paths: dict[str, Path]) -> AnalysisArtifacts:
    media_types = {
        "json": "application/json",
        "candidate-events-csv": "text/csv",
        "hotspot-zones-csv": "text/csv",
        "annotated-video": "video/mp4",
    }
    def artifact(key: str, kind: str) -> AnalysisArtifact | None:
        path = paths[key]
        if not path.is_file():
            return None
        return AnalysisArtifact(
            kind=kind,
            filename=path.name,
            media_type=media_types[key],
        )

    return AnalysisArtifacts(
        json_report=artifact("json", "json-report"),
        candidate_events_csv=artifact(
            "candidate-events-csv", "candidate-events-csv"
        ),
        hotspot_zones_csv=artifact("hotspot-zones-csv", "hotspot-zones-csv"),
        annotated_video=artifact("annotated-video", "annotated-video"),
    )


def _compact_result(pipeline_result: PipelineResult) -> dict[str, Any]:
    report = pipeline_result.report
    return {
        "video_analysis": report["video_analysis"],
        "detection_summary": report["detection_summary"],
        "interaction_risk_summary": report["interaction_risk_summary"],
        "near_miss_candidate_events": report["near_miss_candidate_events"],
        "camera_hotspot_summary": report["camera_hotspot_summary"],
        "warning_alert_summary": report["warning_alert_summary"],
        "trajectory_summary": _compact_trajectory_summary(pipeline_result),
        "limitations": report["limitations"],
    }


def _compact_trajectory_summary(pipeline_result: PipelineResult) -> dict[str, Any]:
    """Expose bounded image-space trails without returning frame histories."""
    from math import isfinite

    max_tracks = 40
    max_points = 30
    tracks = []
    for (class_name, track_id), points in sorted(
        getattr(pipeline_result, "trajectory_trails", {}).items(),
        key=lambda item: (item[0][0], item[0][1]),
    )[:max_tracks]:
        if (
            not isinstance(class_name, str)
            or not class_name.strip()
            or isinstance(track_id, bool)
            or not isinstance(track_id, int)
        ):
            continue
        compact_points = []
        for point in points[-max_points:]:
            frame_index = point.get("frame_index")
            timestamp = point.get("timestamp_seconds")
            x = point.get("x")
            y = point.get("y")
            finite_coordinates = all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and isfinite(float(value))
                for value in (timestamp, x, y)
            )
            if isinstance(frame_index, bool) or not isinstance(frame_index, int) or not finite_coordinates:
                continue
            compact_points.append({
                "frame_index": frame_index,
                "timestamp_seconds": float(timestamp),
                "x": float(x),
                "y": float(y),
            })
        if compact_points:
            latest = getattr(pipeline_result, "trajectory_examples", {}).get((class_name, track_id), {})
            tracks.append({
                "class_name": class_name,
                "track_id": int(track_id),
                "direction": latest.get("direction"),
                "points": compact_points,
            })
    return {
        "coordinate_space": "image-space-pixels",
        "tracks": tracks,
    }


def _copy_result(result: dict[str, Any]) -> dict[str, Any]:
    import copy

    return copy.deepcopy(result)
