# ROADGUARD vision service

Python 3.11+ FastAPI service using Ultralytics YOLO and OpenCV. Install `requirements.txt`, configure `MODEL_PATH` and `UPLOAD_DIRECTORY`, then run:

```powershell
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Detection

`POST /analyze` accepts MP4, AVI, MOV, or MKV uploads, reads frames with OpenCV, and returns actual video-derived detections for pedestrians, cars, motorcycles, buses, and trucks. Each detection includes the COCO class ID, confidence, bounding box, and optional ByteTrack ID. The detector uses `model.track(..., tracker="bytetrack.yaml", persist=True)` by default.

`POST /risk` remains a separate TTC calculation endpoint. YOLO object detection does not constitute collision prediction; geometry, calibration, movement estimation, and risk analysis must be integrated separately.

## Model setup and licensing

If `MODEL_PATH` is empty, Ultralytics downloads the small `yolo11n.pt` pretrained checkpoint on first use. For offline or controlled deployments, download a permitted checkpoint from the official Ultralytics distribution and set `MODEL_PATH` to its local path. Do not commit weights. Review the current Ultralytics and pretrained-model licensing terms before commercial or competition deployment.

The default COCO classes cover the supported road objects. Detection confidence is controlled by `DETECTION_CONFIDENCE` and defaults to `0.35`. Uploads are stored under `UPLOAD_DIRECTORY` and should be protected and cleaned by the deployment.
