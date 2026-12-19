# ROADGUARD frontend

# ROADGUARD frontend

React/Vite operator dashboard. Copy `.env.example` to `.env`, run `npm install`, and start with `npm run dev`.

The frontend communicates with Express through `VITE_API_BASE_URL`. The Simulation page retains the simulated risk calculator and now includes video analysis. Uploads are sent as multipart field `video`; queued and processing jobs are polled until completion or failure. Progress is intentionally indeterminate because the current backend does not expose reliable frame progress.

Video analysis results are explicitly labelled video-derived. They contain image-space risk estimation and camera-based hotspot zones, not calibrated collision probabilities or geographic accident locations.

The Dashboard retrieves the latest completed result using the persisted analysis ID. Only compact metadata and summary counts are stored locally; detailed event, risk, hotspot, and warning sections are fetched from Express when the analysis remains available. Expired or unavailable jobs show the saved compact overview with a stale-data message.
