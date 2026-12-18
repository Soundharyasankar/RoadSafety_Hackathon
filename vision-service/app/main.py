import os
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from .risk import classify_risk

app = FastAPI(title="ROADGUARD Vision Service", version="1.0.0")
upload_directory = Path(os.getenv("UPLOAD_DIRECTORY", "./uploads"))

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
    return {"status": "accepted", "filename": destination.name, "source": "video-derived", "detections": []}
