# ROADGUARD

Predictive pedestrian–vehicle collision prevention system for the Road Safety Innovation Challenge 2027.

## Problem

Road users often receive no useful warning before a vehicle and pedestrian enter a conflict zone. ROADGUARD combines live-event APIs, an interactive simulation, and an optional computer-vision service to make risk signals visible to operators without claiming unsupported accident-reduction performance.

## Proposed solution and road-safety theme

The platform estimates time to collision (TTC), classifies conflict severity, stores near-miss events, and presents warnings and hotspots. The target users are pedestrians, drivers, road-safety operators, and transport planners. Simulation values are explicitly labelled; video-derived estimates and future sensor readings remain distinct.

## Innovative features

- Configurable TTC-based risk engine with edge-case handling.
- Browser simulation for demonstrations without hardware.
- Optional YOLO-compatible vision service boundary.
- Warning, near-miss, hotspot, and report API surfaces.
- MongoDB persistence when configured, with clear failure reporting.

## Architecture

```mermaid
flowchart LR
  UI[React dashboard and simulation] --> API[Express API]
  API --> DB[(MongoDB)]
  API --> VISION[FastAPI vision service]
  VISION --> MODEL[YOLO-compatible model]
  API --> REPORT[Analytics and reports]
```

## Technology stack

React + Vite, Express, Mongoose, JWT-ready authentication boundary, FastAPI-compatible Python service, pytest, and GitHub Actions.

## Project structure

```text
frontend/       React operator dashboard
backend/        Express API and MongoDB models
vision-service/ Python video/detection service and risk engine
docs/           Architecture, API, testing, and submission guidance
datasets/       Dataset and model source notes
scripts/        Local helper scripts
```

## Installation and configuration

Copy `.env.example` to `.env` and replace secrets locally. Never commit `.env`, credentials, model weights, private videos, or restricted datasets.

```powershell
cd frontend; npm install
cd ..\backend; npm install
```

MongoDB is optional for the health endpoint and simulation. Set `MONGODB_URI` to enable persistence. Python 3.11+ and `pip install -r vision-service/requirements.txt` are required for the vision service.

## Run

```powershell
cd frontend; npm run dev
cd backend; npm run dev
cd vision-service; uvicorn app.main:app --reload --port 8000
```

Open the Vite URL and use Simulation to generate clearly labelled simulated events. The vision upload endpoint accepts configured video files only; supported formats depend on the installed OpenCV build (commonly MP4, AVI, and MOV).

## API documentation

`GET /api/health`, `POST /api/events`, `GET /api/analytics/summary`, `GET /api/reports/near-misses`, and `POST /api/auth/login` are implemented in the backend. The vision service exposes `GET /health`, `POST /analyze`, and `POST /risk`.

## Testing

```powershell
cd frontend; npm run build
cd ..\backend; npm test; npm run lint
cd ..\vision-service; python -m pytest
```

Python and Docker are not installed in the current validation environment, so those commands must be run in CI or a Python-enabled workstation.

## Data, models, limitations, and future work

See [datasets/sources.md](datasets/sources.md) for attribution and licensing checks. No model weights or restricted datasets are included. Video detection is a boundary implementation until a licensed model is configured; estimates are not safety-critical guarantees. Future work includes calibrated camera geometry, authenticated role management, sensor adapters, model evaluation, and deployment observability.

## Contributors

Road Safety Innovation Challenge team. Add named contributors and submission documents under `docs/` when confirmed; do not fabricate results.
