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

## Real-video smoke test

Provide a local road video; do not commit it to Git. From this directory, run:

```powershell
.\.venv\Scripts\python.exe tests\manual_yolo_video_test.py .\sample-video.mp4
```

You can provide explicit weights, sample fewer frames, or limit processing:

```powershell
.\.venv\Scripts\python.exe tests\manual_yolo_video_test.py .\sample-video.mp4 `
  --model .\models\yolo11n.pt --sample-every 5 --max-frames 300
```

The script uses the production `VehiclePedestrianDetector` and `process_video` implementations. It prints processed-frame counts, per-class totals, confidence, bounding-box coordinates, and ByteTrack IDs. To write an annotated MP4 without overwriting the input:

```powershell
.\.venv\Scripts\python.exe tests\manual_yolo_video_test.py `
  .\sample-videos\night_pedestrian_crossing.mp4 `
  --output .\sample-videos\night_pedestrian_crossing-annotated.mp4
```

The annotated output includes class labels, confidence scores, and tracking IDs. The script also reports frame dimensions, portrait/landscape orientation, FPS, duration, box-bound violations, track gaps, and high-overlap same-class detections. The result source is `video-derived`, and detections alone are not collision prediction.

If no `MODEL_PATH` or `--model` is supplied, Ultralytics attempts to load `yolo11n.pt` and may download it on first use. A missing model, unavailable download, unsupported video, unreadable video, or inference error is reported and exits non-zero. The script reports whether CUDA is available but runs on CPU when it is not.
