# ROADGUARD vision service

Python 3.11+ FastAPI service. Install `requirements.txt`, configure `MODEL_PATH` and `UPLOAD_DIRECTORY`, then run `uvicorn app.main:app --reload --port 8000`. The service accepts MP4, AVI, MOV, and MKV uploads. YOLO weights are intentionally not included; verify model and dataset licenses before configuring a model.
