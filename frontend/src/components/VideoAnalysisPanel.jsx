import React, { useEffect, useRef, useState } from 'react';
import {
  MAX_VIDEO_UPLOAD_BYTES,
  createAnalysisJob,
  downloadAnalysisArtifact,
  getAnalysisJob,
  getAnalysisResult
} from '../services/analysisApi.js';

const SUPPORTED_EXTENSIONS = new Set(['.mp4', '.avi', '.mov', '.mkv']);
const POLL_INTERVAL_MS = 2000;

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 1024) return `${bytes || 0} B`;
  const units = ['KB', 'MB', 'GB'];
  let value = bytes;
  let unit = -1;
  do {
    value /= 1024;
    unit += 1;
  } while (value >= 1024 && unit < units.length - 1);
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[unit]}`;
}

function validateFile(file) {
  if (!file) return 'Select a video before starting an analysis.';
  const extension = `.${file.name.split('.').pop()?.toLowerCase()}`;
  if (!SUPPORTED_EXTENSIONS.has(extension)) return 'Supported video formats are MP4, AVI, MOV, and MKV.';
  if (file.size === 0) return 'The selected video is empty.';
  if (file.size > MAX_VIDEO_UPLOAD_BYTES) return `The video must be no larger than ${formatBytes(MAX_VIDEO_UPLOAD_BYTES)}.`;
  return '';
}

function Metric({ label, value }) {
  if (value === undefined || value === null) return null;
  return <div className="metric"><span>{label}</span><strong>{value}</strong></div>;
}

function SummarySection({ title, children }) {
  return <section className="analysis-section"><h4>{title}</h4>{children}</section>;
}

function labelPlacement(track, points, width, height, placedLabels) {
  const text = `ID ${track.track_id}`;
  const finalPoint = points[points.length - 1];
  const estimatedWidth = Math.max(28, text.length * 7);
  const estimatedHeight = 14;
  const candidates = [
    { x: finalPoint.x + 8, y: finalPoint.y - 8, anchor: 'start' },
    { x: finalPoint.x + 8, y: finalPoint.y + 16, anchor: 'start' },
    { x: finalPoint.x - 8, y: finalPoint.y - 8, anchor: 'end' },
    { x: finalPoint.x - 8, y: finalPoint.y + 16, anchor: 'end' }
  ];
  const toBox = candidate => {
    const x = candidate.anchor === 'end' ? candidate.x - estimatedWidth : candidate.x;
    const clampedX = Math.max(0, Math.min(x, width - estimatedWidth));
    const clampedY = Math.max(estimatedHeight, Math.min(candidate.y, height - 3));
    return {
      x: candidate.anchor === 'end' ? clampedX + estimatedWidth : clampedX,
      y: clampedY,
      left: clampedX,
      right: clampedX + estimatedWidth,
      top: clampedY - estimatedHeight,
      bottom: clampedY + 3,
      anchor: candidate.anchor
    };
  };
  const overlaps = (first, second) => (
    first.left < second.right
    && first.right > second.left
    && first.top < second.bottom
    && first.bottom > second.top
  );
  const boxes = candidates.map(toBox);
  const chosen = boxes.find(box => !placedLabels.some(label => overlaps(box, label))) || boxes[0];
  placedLabels.push(chosen);
  return { x: chosen.x, y: chosen.y, anchor: chosen.anchor };
}

export function TrajectoryVisualization({ result }) {
  const [selectedTrack, setSelectedTrack] = useState('all');
  const rawTracks = Array.isArray(result?.trajectory_summary?.tracks)
    ? result.trajectory_summary.tracks.filter(track => (
      track && typeof track.class_name === 'string'
      && Number.isInteger(track.track_id)
      && Array.isArray(track.points)
      && track.points.length > 0
    ))
    : [];
  const video = result?.video_analysis || {};
  const width = Number.isFinite(video.video_width) && video.video_width > 0 ? video.video_width : null;
  const height = Number.isFinite(video.video_height) && video.video_height > 0 ? video.video_height : null;
  const tracks = width && height
    ? rawTracks.map(track => ({
      ...track,
      points: track.points.filter(point => (
        point
        && Number.isFinite(point.x)
        && Number.isFinite(point.y)
        && point.x >= 0
        && point.y >= 0
        && point.x <= width
        && point.y <= height
      ))
    })).filter(track => track.points.length > 0)
    : [];
  if (!tracks.length) {
    return <SummarySection title="Optional trajectory visualization"><p className="muted">Trajectory information is not available for this analysis.</p></SummarySection>;
  }
  const visibleTracks = selectedTrack === 'all' ? tracks : tracks.filter(track => `${track.class_name}:${track.track_id}` === selectedTrack);
  const colors = { person: '#0d9488', pedestrian: '#0d9488', car: '#3b82f6', motorcycle: '#8b5cf6', bus: '#f59e0b', truck: '#ef4444' };
  const placedLabels = [];
  return <SummarySection title="Optional trajectory visualization">
    <p className="section-note">Image-space trails from tracking identifiers. Coordinates are pixels, not GPS paths or real-world speeds.</p>
    <label className="trajectory-select">Track
      <select value={selectedTrack} onChange={event => setSelectedTrack(event.target.value)}>
        <option value="all">All tracks</option>
        {tracks.map(track => <option key={`${track.class_name}:${track.track_id}`} value={`${track.class_name}:${track.track_id}`}>{track.class_name} · ID {track.track_id}</option>)}
      </select>
    </label>
    <div className="trajectory-frame">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Image-space object trajectory trails">
        <rect width={width} height={height} className="trajectory-canvas" />
        {visibleTracks.map(track => {
          const points = track.points;
          const color = colors[track.class_name.toLowerCase()] || '#64748b';
          const label = labelPlacement(track, points, width, height, placedLabels);
          return <g key={`${track.class_name}:${track.track_id}`} className="trajectory-track">
            {points.length > 1 && <polyline points={points.map(point => `${point.x},${point.y}`).join(' ')} fill="none" stroke={color} strokeWidth={Math.max(width, height) / 240} />}
            {points.map((point, index) => <circle key={`${point.frame_index}-${index}`} cx={point.x} cy={point.y} r={Math.max(width, height) / 170} fill={color} opacity={index === points.length - 1 ? 1 : .55} />)}
            {points.length > 0 && <text x={label.x} y={label.y} textAnchor={label.anchor} fill={color}>ID {track.track_id}</text>}
          </g>;
        })}
      </svg>
    </div>
    <div className="trajectory-legend">{Object.entries(colors).filter(([name]) => tracks.some(track => track.class_name.toLowerCase() === name)).map(([name, color]) => <span key={name}><i style={{ backgroundColor: color }} />{name}</span>)}</div>
    <p className="trajectory-caption">Track IDs identify detections within this video and are not permanent object identities.</p>
  </SummarySection>;
}

export function ResultView({ result }) {
  const video = result?.video_analysis;
  const detection = result?.detection_summary;
  const interaction = result?.interaction_risk_summary;
  const hotspots = result?.camera_hotspot_summary;
  const warnings = result?.warning_alert_summary;
  const events = Array.isArray(result?.near_miss_candidate_events) ? result.near_miss_candidate_events : [];
  const zones = Array.isArray(hotspots?.zones) ? hotspots.zones : [];
  return <div className="analysis-results">
    <h3>Video-derived analysis</h3>
    {video && <SummarySection title="Video information">
      <div className="metrics">
        <Metric label="Video" value={video.video_filename} />
        <Metric label="Processed frames" value={video.processed_frames} />
        <Metric label="Frame rate" value={video.fps} />
        <Metric label="Duration (seconds)" value={video.video_duration_seconds} />
        <Metric label="Processing status" value={video.processing_status} />
      </div>
    </SummarySection>}
    {detection && <SummarySection title="Detection summary">
      <div className="metrics">
        <Metric label="Total detections" value={detection.total_detections} />
        <Metric label="Pedestrian detections" value={detection.pedestrian_detection_count} />
        <Metric label="Vehicle detections" value={detection.vehicle_detection_count} />
      </div>
    </SummarySection>}
    {interaction && <SummarySection title="Image-space risk estimation">
      <div className="metrics">
        <Metric label="Interaction observations" value={interaction.total_interaction_observations} />
        {Object.entries(interaction.risk_counts || {}).map(([level, count]) => <Metric key={level} label={`${level} observations`} value={count} />)}
      </div>
    </SummarySection>}
    <SummarySection title="Candidate near-miss events">
      {events.length === 0 ? <p className="muted">No candidate near-miss events were reported.</p> : <div className="table-wrap"><table><thead><tr><th>Event</th><th>Risk</th><th>Start</th></tr></thead><tbody>{events.map((event) => <tr key={event.event_id}><td>{event.event_id}</td><td>{event.peak_risk_level || '—'}</td><td>{event.start_timestamp ?? '—'}</td></tr>)}</tbody></table></div>}
    </SummarySection>
    <SummarySection title="Camera-based hotspot zones">
      {zones.length === 0 ? <p className="muted">No hotspot zones with reported events.</p> : <div className="metrics">{zones.map((zone) => <Metric key={zone.zone_id} label={zone.zone_id} value={`${zone.event_count ?? 0} events`} />)}</div>}
    </SummarySection>
    {warnings && <SummarySection title="Warning alert summary">
      <div className="metrics">
        <Metric label="Total alerts" value={warnings.total_alerts} />
        <Metric label="Active alerts" value={warnings.active_alerts} />
        <Metric label="Resolved alerts" value={warnings.resolved_alerts} />
      </div>
    </SummarySection>}
    <TrajectoryVisualization result={result} />
  </div>;
}

export default function VideoAnalysisPanel({ onCompleted }) {
  const [file, setFile] = useState(null);
  const [selectionError, setSelectionError] = useState('');
  const [error, setError] = useState('');
  const [job, setJob] = useState(null);
  const [analysisId, setAnalysisId] = useState('');
  const [result, setResult] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [downloading, setDownloading] = useState('');
  const timerRef = useRef(null);
  const activeRequestRef = useRef(null);
  const uploadControllerRef = useRef(null);
  const downloadControllerRef = useRef(null);
  const mountedRef = useRef(true);

  const active = isUploading || job?.status === 'queued' || job?.status === 'processing';

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (timerRef.current) clearTimeout(timerRef.current);
      activeRequestRef.current?.abort();
      uploadControllerRef.current?.abort();
      downloadControllerRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!analysisId) return undefined;
    let cancelled = false;
    let terminal = false;
    let requestController = null;
    const poll = async () => {
      if (cancelled || !mountedRef.current || requestController) return;
      const controller = new AbortController();
      requestController = controller;
      activeRequestRef.current = controller;
      try {
        const nextJob = await getAnalysisJob(analysisId, controller.signal);
        if (cancelled || !mountedRef.current) return;
        setJob(nextJob);
        if (nextJob.status === 'completed') {
          terminal = true;
          const completed = await getAnalysisResult(analysisId, controller.signal);
          if (!cancelled && mountedRef.current) {
            setResult(completed.result);
            onCompleted?.(nextJob);
          }
          return;
        }
        if (nextJob.status === 'failed') {
          terminal = true;
          return;
        }
      } catch (pollError) {
        if (!cancelled && mountedRef.current && pollError.name !== 'AbortError') {
          setError(pollError.message);
          if ([404, 422].includes(pollError.status)) terminal = true;
        }
      } finally {
        if (activeRequestRef.current === controller) activeRequestRef.current = null;
        requestController = null;
        if (!cancelled && mountedRef.current && !terminal) {
          timerRef.current = setTimeout(poll, POLL_INTERVAL_MS);
        }
      }
    };
    poll();
    return () => {
      cancelled = true;
      if (timerRef.current) clearTimeout(timerRef.current);
      requestController?.abort();
    };
  }, [analysisId]);

  function chooseFile(event) {
    const nextFile = event.target.files?.[0] || null;
    setSelectionError(validateFile(nextFile));
    setFile(nextFile);
    setError('');
    setResult(null);
  }

  async function submit(event) {
    event.preventDefault();
    const validation = validateFile(file);
    if (validation) {
      setSelectionError(validation);
      return;
    }
    setIsUploading(true);
    setError('');
    setSelectionError('');
    setJob(null);
    setAnalysisId('');
    setResult(null);
    const controller = new AbortController();
    uploadControllerRef.current = controller;
    try {
      const created = await createAnalysisJob(file, controller.signal);
      if (!mountedRef.current) return;
      setAnalysisId(created.analysis_id);
      setJob(created);
    } catch (uploadError) {
      if (mountedRef.current) setError(uploadError.message);
    } finally {
      if (uploadControllerRef.current === controller) uploadControllerRef.current = null;
      if (mountedRef.current) setIsUploading(false);
    }
  }

  async function download(kind, path) {
    if (!analysisId) return;
    setDownloading(kind);
    const controller = new AbortController();
    downloadControllerRef.current = controller;
    try {
      const artifact = await downloadAnalysisArtifact(analysisId, path, controller.signal);
      const url = URL.createObjectURL(artifact.blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = artifact.filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (downloadError) {
      if (mountedRef.current && downloadError.name !== 'AbortError') setError(downloadError.message);
    } finally {
      if (downloadControllerRef.current === controller) downloadControllerRef.current = null;
      if (mountedRef.current) setDownloading('');
    }
  }

  return <section className="analysis-panel">
    <div className="section-heading"><div><h3>Video analysis</h3><p>Upload a road video for video-derived detection, image-space risk estimation, candidate near-miss events, and camera-based hotspot zones.</p></div><span className="source-badge">Video-derived</span></div>
    <form className="upload-form" onSubmit={submit}>
      <label className="file-picker">Select video<input type="file" accept=".mp4,.avi,.mov,.mkv,video/mp4,video/avi,video/quicktime,video/x-matroska" onChange={chooseFile} disabled={active} /></label>
      {file && <p className="file-meta">{file.name} · {formatBytes(file.size)}</p>}
      {selectionError && <p className="error">{selectionError}</p>}
      <button type="submit" disabled={active || !file}>{isUploading ? 'Uploading…' : active ? 'Analysis in progress…' : 'Upload and analyze'}</button>
    </form>
    {job && <div className={`job-status status-${job.status}`} aria-live="polite"><div><strong>Analysis {job.status}</strong><span className="analysis-id">ID: {job.analysis_id}</span></div>{job.status === 'queued' || job.status === 'processing' ? <div className="indeterminate-progress" role="progressbar" aria-label="Analysis in progress" /> : null}{job.status === 'failed' && <p className="error">{job.error?.message || 'Video analysis failed.'}</p>}</div>}
    {error && <p className="error" role="alert">{error}</p>}
    {result && <><ResultView result={result} /><div className="download-actions"><button onClick={() => download('json', `reports/json`)} disabled={downloading !== ''}>{downloading === 'json' ? 'Preparing…' : 'Download JSON report'}</button><button onClick={() => download('events', `reports/candidate-events-csv`)} disabled={downloading !== ''}>{downloading === 'events' ? 'Preparing…' : 'Download candidate-events CSV'}</button><button onClick={() => download('hotspots', `reports/hotspot-zones-csv`)} disabled={downloading !== ''}>{downloading === 'hotspots' ? 'Preparing…' : 'Download hotspot-zones CSV'}</button><button onClick={() => download('video', 'annotated-video')} disabled={downloading !== ''}>{downloading === 'video' ? 'Preparing…' : 'Download annotated video'}</button></div></>}
  </section>;
}
