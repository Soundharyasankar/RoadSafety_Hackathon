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

## Stage 8 Milestones 1-2: analysis contract and reusable pipeline

The reusable Stage 1-7 execution flow is implemented in
`app/analysis_pipeline.py`. It accepts a local video path and an artifact output
directory, then executes the existing stages in order:

```text
Detection and ByteTrack
  -> movement analysis
  -> interaction-risk analysis
  -> near-miss candidate detection
  -> camera hotspot analytics
  -> warning management
  -> JSON and CSV report generation
```

The function returns the existing stage outputs together with report paths and
the annotated-video path. Each invocation creates fresh movement, interaction,
near-miss, hotspot, and warning state. The input video is never used as an
output path.

The manual CLI continues to be the real-video smoke-test entry point and now
calls this reusable pipeline. Its default artifacts are written to
`<video-directory>\reports`; use `--output` for an explicit annotated-video
path and `--report-output-dir` for a different artifact directory.

`app/analysis_contract.py` defines the additive future job contract without
adding endpoints yet. A job contains:

- `analysis_id`
- `status`: `queued`, `processing`, `completed`, or `failed`
- original filename display metadata
- UTC creation and optional completion timestamps
- optional frame-based progress
- compact video-derived image-space summary
- safe artifact filenames for the JSON report, two CSV reports, and annotated
  video when available
- sanitized error code and message when processing fails

The contract intentionally contains no internal filesystem paths. It also
does not describe simulated risk values as video analysis. All Stage 3
conflict times remain image-space heuristic estimates and are not physically
calibrated real-world TTC.

## Stage 8 Milestone 3: asynchronous analysis jobs

Milestone 3 adds bounded, in-process analysis jobs around the reusable
pipeline. Existing `/health`, `/risk`, and `/analyze` endpoints are unchanged.

### Configuration

The job service uses these optional environment variables:

```text
ANALYSIS_UPLOAD_DIRECTORY=./analysis-uploads
ANALYSIS_OUTPUT_DIRECTORY=./analysis-artifacts
MAX_ANALYSIS_UPLOAD_BYTES=104857600
ANALYSIS_MAX_WORKERS=1
ANALYSIS_MAX_QUEUE_SIZE=2
```

The default upload limit is 100 MiB. Uploads are streamed in chunks, assigned
generated server-side filenames, and never use the client filename as a path.
The default bounded capacity accepts one active analysis and two queued
analyses. When all capacity is occupied, a new upload receives HTTP `503`.

### Job endpoints

Create a job:

```powershell
curl.exe -X POST http://localhost:8000/analysis-jobs `
  -F "video=@sample-videos\night_pedestrian_crossing.mp4"
```

Response (`202`):

```json
{
  "analysis_id": "generated-id",
  "status": "queued"
}
```

Inspect status:

```text
GET /analysis-jobs/{analysis_id}
```

The response contains `queued`, `processing`, `completed`, or `failed`,
timestamps, safe artifact filenames, and a compact summary when complete.
Progress is currently `null`: the existing pipeline does not expose a reliable
processed-frame callback without changing its established frame-processing
behavior.

Retrieve the compact completed result:

```text
GET /analysis-jobs/{analysis_id}/result
```

The result contains video metadata, detection summaries, interaction-risk
summaries, candidate events, hotspot summaries, warning summaries, and
limitations. Unbounded per-frame detection arrays are not returned.

Download reports:

```text
GET /analysis-jobs/{analysis_id}/reports/json
GET /analysis-jobs/{analysis_id}/reports/candidate-events-csv
GET /analysis-jobs/{analysis_id}/reports/hotspot-zones-csv
```

Download the annotated video:

```text
GET /analysis-jobs/{analysis_id}/annotated-video
```

Jobs return `404` for unknown IDs, `409` while processing is incomplete,
`422` for sanitized analysis failures, `400` for unsupported report types, and
`413` for uploads exceeding the configured size limit.

Jobs and their state are stored in memory only. Upload files are removed after
processing, while successful report and annotated-video artifacts remain in
the configured artifact directory. Failed-job artifacts are cleaned up. A
service restart loses queued, processing, and completed job state; this
milestone does not provide durable storage, external queues, or
production-grade job durability.

If no `MODEL_PATH` or `--model` is supplied, Ultralytics attempts to load `yolo11n.pt` and may download it on first use. A missing model, unavailable download, unsupported video, unreadable video, or inference error is reported and exits non-zero. The script reports whether CUDA is available but runs on CPU when it is not.

## Stage 2 movement analysis

`app/movement_analysis.py` is a reusable pixel-trajectory module. It keys history by `(class_name, track_id)`, calculates bounding-box centers, and uses `frame_index / FPS` timestamps to calculate elapsed time, horizontal and vertical movement, direction, displacement, and pixel velocity. A missing observation does not reset a track; the next observation uses the actual elapsed frame gap. Pixel velocity is image-space only and is not km/h.

The manual smoke test can visualize recent center points, class-colored trails, and movement arrows:

```powershell
.\.venv\Scripts\python.exe tests\manual_yolo_video_test.py `
  .\sample-videos\night_pedestrian_crossing.mp4 `
  --trail-points 30 --smoothing-alpha 0.35 `
  --output .\sample-videos\night_pedestrian_crossing-stage2-annotated.mp4
```

Trails contain only observed centers; missing detections are not connected by synthetic straight-line interpolation. `--trail-points` bounds each `(class_name, track_id)` trail. `--smoothing-alpha` enables an exponential moving average for pixel velocity while retaining the raw velocity in the output. An alpha of `1` uses raw velocity. Neither raw nor smoothed pixel velocity represents real-world speed.

The available night validation video is portrait (`2160x3840`), 25 FPS, 293 frames, and 11.720 seconds. The latest run processed all 293 frames, produced 261 pedestrian and 161 car detections, and reported zero bounding-box violations. It generated five repeated track IDs and five movement trajectories. No daytime video is currently present under `sample-videos/`; daytime validation remains pending.

## Stage 3 interaction analysis

`app/interaction_analysis.py` consumes Stage 2 movement records and evaluates only pedestrian–vehicle pairs. For each pair it calculates image-space relative position and relative velocity, projects both positions through a configurable short horizon, and estimates the first time the projected separation enters a configurable pixel conflict radius. Pairs moving apart, moving in parallel without a projected intersection, stationary pairs, and invalid movement data return LOW/no-conflict results rather than a false HIGH risk.

The default manual-demo parameters are:

```text
prediction horizon: 2.0 seconds
conflict radius:    80 pixels
medium threshold:   2.0 seconds
high threshold:     0.75 seconds
```

These are image-space heuristics, not calibrated road distances or physical TTC. This stage does implement heuristic image-space trajectory conflict estimation and an `estimated_time_to_conflict` value; that field is deliberately named to distinguish it from physically calibrated, real-world time-to-collision. Physically calibrated collision prediction, real-world TTC, and database behavior are not implemented.

Run deterministic tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The manual video demonstration prints pedestrian ID, vehicle ID, interaction status, projected conflict status, estimated image-space conflict time, and risk level after the existing detection and movement output.

The latest night validation used:

```text
293 frames, 422 detections, 5 repeated track IDs, 0 box violations
3 observed pedestrian–vehicle pair results
all observed pairs: LOW / no predicted conflict
```

The annotated Stage 3 output is written separately to:

```text
sample-videos/night_pedestrian_crossing-stage3-annotated.mp4
```

## Stage 4 near-miss candidate events

`app/near_miss_detection.py` consumes Stage 3 interaction results. It does not
repeat the risk calculation. An observation is eligible only when it has a
valid pedestrian/vehicle track pair, a finite timestamp and estimated
image-space conflict time, `trajectory_conflict` is true, and `risk_level` is
`HIGH`. MEDIUM or LOW observations and proximity without trajectory-conflict
evidence are ignored.

Eligible observations are grouped by `(pedestrian_track_id, vehicle_track_id)`.
Repeated observations update one `ACTIVE` event rather than creating a new
event per frame. The default `0.5` second event-gap tolerance allows a brief
missing observation to continue the same event when the pair reappears. A
larger gap closes the previous event at its last observed timestamp and starts
a new event. No missing observation or risk value is interpolated. Duplicate
and out-of-order timestamps are ignored.

Event identity is limited by the tracking data supplied by ByteTrack. The
detector cannot determine whether a later observation with the same track IDs
belongs to the same physical objects after ByteTrack has reused those IDs.
The gap tolerance prevents continuation across gaps larger than its configured
window, but it cannot detect ID reuse that occurs within that window. This is
an explicit limitation rather than a second tracking system.

Each event records its stable event ID, pair IDs, vehicle class, start and last
observed timestamps, optional end timestamp, duration, observation count,
minimum estimated image-space conflict time, peak interaction status, and
`ACTIVE` or `CLOSED` lifecycle state. `finalize()` closes active events at the
end of a video. `summary()` reports total, active and closed counts, vehicle
class/risk groupings, durations, and serialized event details.

The manual demonstration feeds the existing Stage 3 results into the event
detector and accepts an optional gap tolerance:

```powershell
.\.venv\Scripts\python.exe tests\manual_yolo_video_test.py `
  .\sample-videos\night_pedestrian_crossing.mp4 `
  --event-gap-tolerance 0.5 `
  --output .\sample-videos\night_pedestrian_crossing-stage4-annotated.mp4
```

These are image-space near-miss **candidate events**, not confirmed real-world
near misses. The system has no camera calibration, physical distance model,
real-world speed, physically calibrated collision probability, database
persistence, external warning notification, or geographic hotspot analytics.

## Stage 5 camera-based hotspot analytics

`app/hotspot_analytics.py` aggregates Stage 4 image-space candidate events
into rectangular zones in a fixed camera view. It is not GPS-based geographic
hotspot mapping. The default grid is three rows by three columns, with stable
row-major IDs `zone-1` through `zone-9`. Boundaries are calculated from the
actual video width and height using integer division, so portrait and
landscape frames are supported and non-even dimensions remain fully covered
without overlapping zones.

Each Stage 4 event is assigned once using its stored
`representative_position`. The position is selected when the Stage 4 event is
created: an explicit conflict or representative position is preferred;
otherwise the midpoint of the Stage 3 pedestrian and vehicle current
positions is stored. Events without a finite position are not assigned to an
arbitrary zone. Bounding boxes are not counted in multiple zones.

For each zone, the analyzer reports candidate event count, HIGH-risk candidate
count, distinct pedestrian and vehicle track counts, vehicle-class grouping,
average candidate duration, minimum estimated image-space conflict time, and a
configurable heuristic severity:

```text
0 events:      NONE
1 event:       LOW
2–3 events:    MEDIUM
4+ events:     HIGH
```

Zones are ranked by descending candidate event count and then by stable zone
ID. Zones with no events remain in the output. These rankings describe
concentrations of image-space candidate events in this camera view; they do
not establish that a real-world road location has a high accident rate.

The complete manual pipeline is:

```text
YOLO detection -> ByteTrack -> movement analysis -> interaction risk
-> near-miss candidate events -> camera-zone hotspot analytics
```

Run the Stage 5 demonstration with:

```powershell
.\.venv\Scripts\python.exe tests\manual_yolo_video_test.py `
  .\sample-videos\night_pedestrian_crossing.mp4 `
  --hotspot-rows 3 --hotspot-columns 3 `
  --output .\sample-videos\night_pedestrian_crossing-stage5-annotated.mp4
```

The annotated video retains detection boxes, labels, IDs, centers, trails, and
movement arrows, and adds zone boundaries, zone IDs, event counts, and
severity-based highlighting. Hotspot counts are updated from observed Stage 4
events during processing and summarized again after finalization.

Hotspot results depend on camera placement, camera angle, field of view,
lighting, detection quality, tracking stability, image-space movement
estimation, Stage 3 risk heuristics, and Stage 4 event grouping. Geographic
hotspot analysis requires GPS data or camera calibration and is outside this
stage.

## Stage 6 real-time warning and alert system

`app/warning_system.py` consumes Stage 3 interaction records after risk
analysis. It does not calculate another risk score and does not change Stage 3
thresholds or Stage 4 candidate-event eligibility. The complete pipeline is:

```text
YOLO -> ByteTrack -> movement -> interaction risk -> near-miss events
-> camera hotspots -> in-memory warnings
```

The manager consumes the Stage 3 fields `pedestrian_track_id`,
`vehicle_track_id`, `vehicle_class`, `risk_level`, `estimated_time_to_conflict`,
`interaction_status`, `timestamp`, and current positions when available for
visualization. IDs and timestamps are validated, and non-finite values are
discarded. A missing conflict time is allowed; a supplied invalid conflict
time is rejected. Input interaction dictionaries are never mutated.

Only existing risk levels are used:

```text
HIGH   -> CRITICAL warning
MEDIUM -> CAUTION warning
LOW    -> no warning by default
```

Alerts are keyed by `(pedestrian_track_id, vehicle_track_id)`. The first
qualifying observation creates an `ACTIVE` alert. Newer observations for the
same pair update that alert with status `UPDATED`, including MEDIUM-to-HIGH
escalation. Duplicate or out-of-order timestamps are ignored, so continuous
interactions do not generate one alert per frame. If the pair has not produced
a qualifying observation reaches the resolution timeout, the alert
becomes `RESOLVED`. After resolution, the configurable cooldown suppresses
rapid recreation of the same pair. The manager does not interpolate missing
observations. `finalize()` resolves alerts still active at video end, and
`summary()` reports lifecycle and risk totals.

The current `risk_level` follows the newest accepted observation, so a HIGH
alert can later be updated to MEDIUM and display a caution message. The
`peak_risk_level` remains HIGH for audit history. A MEDIUM-to-HIGH change
updates the existing alert immediately rather than creating a second alert.

Run the warning-enabled manual pipeline with:

```powershell
.\.venv\Scripts\python.exe tests\manual_yolo_video_test.py `
  .\sample-videos\night_pedestrian_crossing.mp4 `
  --alert-resolution-timeout 0.5 --alert-cooldown 0.5 `
  --output .\sample-videos\night_pedestrian_crossing-stage6-annotated.mp4
```

The output preserves the Stage 1–5 boxes, track IDs, trajectories, and camera
zones. Active HIGH alerts are shown in red and MEDIUM alerts in orange with
pair IDs and warning text. Messages may include an **estimated image-space
time-to-conflict**; this is not physical or real-world TTC and does not
represent a confirmed collision. This stage stores alerts in memory only and
does not send SMS, audio, push, frontend, backend, database, or external
notifications.

Warning reliability depends on camera placement, field of view, lighting,
detection quality, tracking stability, and the Stage 3 heuristic. Track-ID
reuse can make two physical interactions appear to be one pair. Real-world
warning decisions require calibrated sensors, validated operating thresholds,
and a separate safety review.

## Stage 7 road-safety report generation and export

`app/report_generation.py` builds a schema-versioned report from the already
generated Stage 1–6 records and summaries. It does not rerun detection,
tracking, movement, interaction, near-miss, hotspot, or warning analysis.

The JSON report contains:

- Video metadata, processing status, dimensions, FPS, frame counts, duration,
  and analysis timestamp.
- Detection totals, pedestrian and vehicle totals, vehicle-class distribution,
  and unique track IDs.
- Interaction observation totals, HIGH/MEDIUM/LOW counts, pair details, and
  existing image-space conflict-time estimates.
- Stage 4 image-space candidate-event details, including lifecycle, duration,
  status history, and minimum conflict time.
- Stage 5 camera-zone boundaries, counts, distinct tracks, class groupings,
  durations, severity, rankings, and empty zones.
- Stage 6 alert IDs, pair IDs, current and peak risk, messages, timestamps,
  status, and resolution information.
- Explicit image-space and heuristic limitations.

Three UTF-8 files are generated:

```text
<video-stem>-road-safety-report.json
<video-stem>-candidate-events.csv
<video-stem>-hotspot-zones.csv
```

Run the complete pipeline and write reports under the default `reports`
directory:

```powershell
.\.venv\Scripts\python.exe tests\manual_yolo_video_test.py `
  .\sample-videos\night_pedestrian_crossing.mp4 `
  --report-output-dir .\sample-videos\reports `
  --output .\sample-videos\night_pedestrian_crossing-stage7-annotated.mp4
```

The report writers create the output directory, use stable column names and
CSV escaping, serialize missing values as empty CSV cells or JSON `null`, and
preserve valid numeric zero values. The input video is never used as an output
report path. Report contents remain limited by camera calibration, lighting,
detection quality, tracking stability, and the heuristic image-space risk
model; candidate events are not confirmed collisions and camera zones are not
geographic locations.
