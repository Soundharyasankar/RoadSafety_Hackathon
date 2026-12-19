# ROADGUARD backend

# ROADGUARD backend

Express API with Mongoose event persistence and a streaming proxy for the asynchronous FastAPI vision service.

Run `npm install`, configure `.env`, and use `npm run dev`. MongoDB is required for persisted events and reports; `/api/health` and `/api/risk` work without it.

## Configuration

`VISION_SERVICE_URL` points to the FastAPI service. `MAX_VIDEO_UPLOAD_BYTES` limits streamed uploads before forwarding, and `VISION_SERVICE_TIMEOUT_MS` bounds requests to the vision service.

## Analysis API

The frontend should call Express only:

- `POST /api/analysis-jobs` with multipart field `video`; returns `202` with `{ "analysis_id": "...", "status": "queued" }`.
- `GET /api/analysis-jobs/:analysisId` returns safe status metadata.
- `GET /api/analysis-jobs/:analysisId/result` returns the completed result, `409` while processing, and `422` for a failed analysis.
- `GET /api/analysis-jobs/:analysisId/reports/json`
- `GET /api/analysis-jobs/:analysisId/reports/candidate-events-csv`
- `GET /api/analysis-jobs/:analysisId/reports/hotspot-zones-csv`
- `GET /api/analysis-jobs/:analysisId/annotated-video`

Uploads are written to a generated temporary filename, streamed to FastAPI, and removed on both success and failure. Downloads are streamed from FastAPI without buffering the complete artifact in Express memory. Unsupported extensions, empty files, oversized uploads, invalid IDs, queue overload, unavailable services, and malformed upstream responses receive sanitized errors.
