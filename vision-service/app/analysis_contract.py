"""API-facing models for a future ROADGUARD video-analysis job."""

from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


AnalysisStatus = Literal["queued", "processing", "completed", "failed"]
ArtifactKind = Literal[
    "json-report",
    "candidate-events-csv",
    "hotspot-zones-csv",
    "annotated-video",
]


class AnalysisError(BaseModel):
    """Safe, client-facing failure information without filesystem details."""

    code: str
    message: str

    @field_validator("code", "message")
    @classmethod
    def _safe_text(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("error fields must be non-empty strings")
        if len(value) > 256 or "\n" in value or "\r" in value:
            raise ValueError("error fields must be short single-line values")
        lowered = value.lower()
        if "traceback" in lowered or "exception" in lowered:
            raise ValueError("error fields must not expose implementation details")
        if "/" in value or "\\" in value:
            raise ValueError("error fields must not contain filesystem paths")
        return value


class AnalysisProgress(BaseModel):
    """Progress values derived from video metadata and processed frames."""

    processed_frames: int = Field(ge=0)
    total_frames: int | None = Field(default=None, ge=0)
    percent: float | None = Field(default=None, ge=0, le=100)

    @field_validator("processed_frames", "total_frames", mode="before")
    @classmethod
    def _strict_frame_count(cls, value: int | None) -> int | None:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError("frame counts must be integers")
        return value

    @field_validator("percent", mode="before")
    @classmethod
    def _finite_percent(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("percent must be a finite number")
        if not isfinite(float(value)):
            raise ValueError("percent must be a finite number")
        return value

    @model_validator(mode="after")
    def _consistent_counts(self) -> "AnalysisProgress":
        if (
            self.total_frames is not None
            and self.processed_frames > self.total_frames
        ):
            raise ValueError("processed_frames must not exceed total_frames")
        return self


class AnalysisSummary(BaseModel):
    """Compact values derived from the completed Stage 1-7 outputs."""

    frames_processed: int | None = Field(default=None, ge=0)
    detections_total: int | None = Field(default=None, ge=0)
    pedestrian_detection_count: int | None = Field(default=None, ge=0)
    vehicle_detection_count: int | None = Field(default=None, ge=0)
    interaction_observations: int | None = Field(default=None, ge=0)
    near_miss_candidate_events: int | None = Field(default=None, ge=0)
    warning_alerts: int | None = Field(default=None, ge=0)
    hotspot_zones: int | None = Field(default=None, ge=0)
    source: Literal["video-derived-image-space"] = "video-derived-image-space"


class AnalysisArtifact(BaseModel):
    """A safe artifact reference; internal paths are intentionally excluded."""

    kind: ArtifactKind
    filename: str
    media_type: str

    @field_validator("filename")
    @classmethod
    def _safe_filename(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("artifact filename must be non-empty")
        if (
            PurePosixPath(value).name != value
            or PureWindowsPath(value).name != value
            or value in {".", ".."}
        ):
            raise ValueError("artifact filename must not contain a path")
        return value

    @field_validator("media_type")
    @classmethod
    def _media_type_present(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("artifact media_type must be non-empty")
        return value


class AnalysisArtifacts(BaseModel):
    json_report: AnalysisArtifact | None = None
    candidate_events_csv: AnalysisArtifact | None = None
    hotspot_zones_csv: AnalysisArtifact | None = None
    annotated_video: AnalysisArtifact | None = None


class AnalysisJob(BaseModel):
    """Stable additive contract for a future asynchronous analysis endpoint."""

    analysis_id: str
    status: AnalysisStatus
    original_filename: str
    created_at: datetime
    completed_at: datetime | None = None
    progress: AnalysisProgress | None = None
    summary: AnalysisSummary | None = None
    artifacts: AnalysisArtifacts = Field(default_factory=AnalysisArtifacts)
    error: AnalysisError | None = None

    @field_validator("analysis_id")
    @classmethod
    def _analysis_id_present(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("analysis_id must be non-empty")
        return value

    @field_validator("original_filename")
    @classmethod
    def _display_filename(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("original_filename must be a non-empty string")
        normalized = value.replace("\\", "/")
        filename = PurePosixPath(normalized).name
        if not filename or filename in {".", ".."}:
            raise ValueError("original_filename must contain a filename")
        return filename

    @field_validator("created_at", "completed_at")
    @classmethod
    def _timezone_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _completion_after_creation(self) -> "AnalysisJob":
        if (
            self.completed_at is not None
            and self.completed_at < self.created_at
        ):
            raise ValueError("completed_at must not precede created_at")
        if self.status == "failed" and self.error is None:
            raise ValueError("failed jobs must include error information")
        if self.status == "completed" and self.completed_at is None:
            raise ValueError("completed jobs must include completed_at")
        return self


def new_analysis_job(original_filename: str) -> AnalysisJob:
    """Create a queued job with only metadata that is currently available."""

    if not isinstance(original_filename, str) or not original_filename.strip():
        raise ValueError("original_filename must be a non-empty string")
    return AnalysisJob(
        analysis_id=str(uuid4()),
        status="queued",
        original_filename=AnalysisJob._display_filename(original_filename),
        created_at=datetime.now(timezone.utc),
    )
