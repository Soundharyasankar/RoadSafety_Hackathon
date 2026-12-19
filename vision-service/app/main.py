import os
import shutil
from pathlib import Path
from uuid import uuid4
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from .analysis_job_manager import (
    AnalysisJobManager,
    QueueFullError,
    UnknownAnalysisJob,
)
from .analysis_pipeline import SUPPORTED_VIDEO_SUFFIXES
from .detection.vehicle_detection import DetectionModelError, VehiclePedestrianDetector
from .risk import classify_risk
from .video_processing import VideoProcessingError, process_video

app = FastAPI(title="ROADGUARD Vision Service", version="1.0.0")
upload_directory = Path(os.getenv("UPLOAD_DIRECTORY", "./uploads"))
analysis_upload_directory = Path(
    os.getenv("ANALYSIS_UPLOAD_DIRECTORY", "./analysis-uploads")
)
analysis_output_directory = Path(
    os.getenv("ANALYSIS_OUTPUT_DIRECTORY", "./analysis-artifacts")
)


def _configured_int(name: str, default: int, minimum: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as error:
        raise RuntimeError(f"{name} must be an integer") from error
    if value < minimum:
        raise RuntimeError(f"{name} must be at least {minimum}")
    return value


analysis_max_upload_bytes = _configured_int(
    "MAX_ANALYSIS_UPLOAD_BYTES", 100 * 1024 * 1024, 1
)
analysis_manager = AnalysisJobManager(
    max_workers=_configured_int("ANALYSIS_MAX_WORKERS", 1, 1),
    max_queue_size=_configured_int("ANALYSIS_MAX_QUEUE_SIZE", 2, 0),
)
detector: VehiclePedestrianDetector | None = None

class RiskRequest(BaseModel):
    distance_meters: float = Field(ge=0)
    closing_speed_mps: float = Field(ge=0)

@app.get("/health")
def health():
    return {"status": "ok", "model_configured": bool(os.getenv("MODEL_PATH"))}

@app.post("/risk")
def risk(request: RiskRequest):
    return classify_risk(request.distance_meters, request.closing_speed_mps).__dict__

@app.post("/analyze")
async def analyze(video: UploadFile = File(...)):
    if not video.filename or Path(video.filename).suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(status_code=400, detail="supported video formats: mp4, avi, mov, mkv")
    upload_directory.mkdir(parents=True, exist_ok=True)
    destination = upload_directory / Path(video.filename).name
    destination.write_bytes(await video.read())
    global detector
    try:
        if detector is None:
            detector = VehiclePedestrianDetector(
                model_path=os.getenv("MODEL_PATH") or None,
                confidence=float(os.getenv("DETECTION_CONFIDENCE", "0.35")),
            )
        result = process_video(destination, detector)
    except DetectionModelError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (ValueError, VideoProcessingError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"status": "processed", "filename": destination.name, **result}


async def _save_analysis_upload(video: UploadFile, destination: Path) -> None:
    written = 0
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > analysis_max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="uploaded video exceeds the configured size limit",
                    )
                handle.write(chunk)
        if written == 0:
            raise HTTPException(status_code=400, detail="uploaded video is empty")
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def _safe_job_or_404(analysis_id: str):
    try:
        return analysis_manager.get_job(analysis_id)
    except UnknownAnalysisJob as error:
        raise HTTPException(status_code=404, detail="analysis job not found") from error


@app.post("/analysis-jobs", status_code=202)
async def create_analysis_job(video: UploadFile = File(...)):
    filename = video.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="supported video formats: mp4, avi, mov, mkv",
        )

    upload_path = analysis_upload_directory / f"{uuid4().hex}{suffix}"
    output_path = analysis_output_directory / uuid4().hex
    job = analysis_manager.create_job(filename, upload_path, output_path)
    try:
        await _save_analysis_upload(video, upload_path)
        analysis_manager.submit(job.analysis_id, model_path=os.getenv("MODEL_PATH") or None)
    except QueueFullError as error:
        upload_path.unlink(missing_ok=True)
        shutil.rmtree(output_path, ignore_errors=True)
        raise HTTPException(
            status_code=503,
            detail="analysis service queue is full",
        ) from error
    except HTTPException:
        upload_path.unlink(missing_ok=True)
        shutil.rmtree(output_path, ignore_errors=True)
        analysis_manager.remove_job(job.analysis_id)
        raise
    except Exception as error:
        upload_path.unlink(missing_ok=True)
        shutil.rmtree(output_path, ignore_errors=True)
        analysis_manager.remove_job(job.analysis_id)
        raise HTTPException(
            status_code=500,
            detail="analysis job could not be accepted",
        ) from error
    finally:
        await video.close()
    return JSONResponse(
        status_code=202,
        content={"analysis_id": job.analysis_id, "status": "queued"},
    )


@app.get("/analysis-jobs/{analysis_id}")
def get_analysis_job(analysis_id: str):
    job = _safe_job_or_404(analysis_id)
    return job.model_dump(mode="json")


@app.get("/analysis-jobs/{analysis_id}/result")
def get_analysis_result(analysis_id: str):
    job = _safe_job_or_404(analysis_id)
    if job.status in {"queued", "processing"}:
        raise HTTPException(status_code=409, detail="analysis is not complete")
    if job.status == "failed":
        raise HTTPException(
            status_code=422,
            detail=(
                job.error.model_dump(mode="json")
                if job.error is not None
                else "video analysis failed"
            ),
        )
    result = analysis_manager.get_result(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail="analysis result is unavailable")
    return {"analysis_id": analysis_id, "status": "completed", "result": result}


@app.get("/analysis-jobs/{analysis_id}/reports/{report_type}")
def download_analysis_report(analysis_id: str, report_type: str):
    _safe_job_or_404(analysis_id)
    if report_type not in {"json", "candidate-events-csv", "hotspot-zones-csv"}:
        raise HTTPException(status_code=400, detail="unsupported report type")
    job = analysis_manager.get_job(analysis_id)
    if job.status != "completed":
        raise HTTPException(status_code=409, detail="analysis is not complete")
    path = analysis_manager.get_artifact_path(analysis_id, report_type)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="requested report is unavailable")
    media_type = "application/json" if report_type == "json" else "text/csv"
    return FileResponse(path, media_type=media_type, filename=path.name)


@app.get("/analysis-jobs/{analysis_id}/annotated-video")
def download_annotated_video(analysis_id: str):
    job = _safe_job_or_404(analysis_id)
    if job.status != "completed":
        raise HTTPException(status_code=409, detail="analysis is not complete")
    path = analysis_manager.get_artifact_path(analysis_id, "annotated-video")
    if path is None or not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="annotated video is unavailable",
        )
    return FileResponse(path, media_type="video/mp4", filename=path.name)
