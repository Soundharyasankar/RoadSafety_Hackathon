import React, { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { getAnalysisResult } from '../services/analysisApi.js';
import { readLatestAnalysis } from '../services/analysisStorage.js';

function valueOrDash(value) {
  return value === undefined || value === null ? '—' : value;
}

function OverviewCard({ label, value }) {
  return <article className="overview-card"><span>{label}</span><strong>{valueOrDash(value)}</strong></article>;
}

function OperatorMetricCard({ label, value, tone }) {
  return <article className={`operator-metric ${tone}`}><span>{label}</span><strong>{valueOrDash(value)}</strong></article>;
}

function RiskBars({ counts }) {
  const levels = ['HIGH', 'MEDIUM', 'LOW'];
  const values = levels.map(level => Number.isFinite(counts?.[level]) ? counts[level] : null);
  const maximum = Math.max(...values.filter(value => value !== null), 0);
  return <div className="risk-bars">{levels.map((level, index) => {
    const count = values[index];
    return <div className="risk-bar-row" key={level}><span>{level}</span><div className="risk-bar-track"><div className={`risk-bar risk-${level.toLowerCase()}`} style={{ width: maximum > 0 && count !== null ? `${(count / maximum) * 100}%` : '0%' }} /></div><strong>{valueOrDash(count)}</strong></div>;
  })}</div>;
}

function DetectionBreakdown({ detection }) {
  const values = [
    ['Total detections', detection?.total_detections],
    ['Pedestrian detections', detection?.pedestrian_detection_count],
    ['Vehicle detections', detection?.vehicle_detection_count]
  ];
  const maximum = Math.max(...values.map(([, value]) => Number.isFinite(value) ? value : 0), 0);
  return <div className="detection-breakdown">{values.map(([label, value]) => <div className="detection-row" key={label}><div><span>{label}</span><strong>{valueOrDash(value)}</strong></div><div className="detection-track"><div className="detection-fill" style={{ width: maximum > 0 && Number.isFinite(value) ? `${(value / maximum) * 100}%` : '0%' }} /></div></div>)}</div>;
}

function HotspotGrid({ hotspots }) {
  const zones = Array.isArray(hotspots?.zones) ? hotspots.zones : [];
  if (!zones.length) return <p className="muted">No camera-based hotspot zones were returned.</p>;
  return <div className="hotspot-grid">{zones.map(zone => <div className={`hotspot-cell severity-${String(zone.severity || 'NONE').toLowerCase()}`} key={zone.zone_id}><strong>{zone.zone_id || 'Unnamed zone'}</strong><span>{valueOrDash(zone.event_count)} events</span><small>{zone.severity || 'Severity unavailable'}</small></div>)}</div>;
}

function DashboardDetails({ result }) {
  const detection = result?.detection_summary;
  const interaction = result?.interaction_risk_summary;
  const hotspots = result?.camera_hotspot_summary;
  const warnings = result?.warning_alert_summary;
  const video = result?.video_analysis;
  const events = Array.isArray(result?.near_miss_candidate_events) ? result.near_miss_candidate_events : [];
  const highRiskZones = Array.isArray(hotspots?.zones) ? hotspots.zones.filter(zone => zone.severity === 'HIGH').length : null;
  return <div className="dashboard-details">
    <div className="dashboard-section"><h3>Detection summary</h3>{detection ? <DetectionBreakdown detection={detection} /> : <p className="muted">Detection summary unavailable.</p>}</div>
    <div className="dashboard-section"><h3>Interaction risk distribution</h3>{interaction ? <RiskBars counts={interaction.risk_counts} /> : <p className="muted">Interaction risk summary unavailable.</p>}</div>
    <div className="dashboard-section dashboard-wide"><h3>Near-Miss Candidate Events</h3>{events.length === 0 ? <p className="muted">No candidate near-miss events were reported.</p> : <div className="table-wrap"><table><thead><tr><th>Event ID</th><th>Pedestrian track</th><th>Vehicle track</th><th>Vehicle class</th><th>Peak risk</th><th>Minimum TTC</th><th>Start</th><th>Status</th></tr></thead><tbody>{events.map(event => <tr key={event.event_id}><td>{valueOrDash(event.event_id)}</td><td>{valueOrDash(event.pedestrian_track_id)}</td><td>{valueOrDash(event.vehicle_track_id)}</td><td>{valueOrDash(event.vehicle_class)}</td><td>{valueOrDash(event.peak_risk_level)}</td><td>{valueOrDash(event.minimum_estimated_time_to_conflict)}</td><td>{valueOrDash(event.start_timestamp)}</td><td>{valueOrDash(event.event_status)}</td></tr>)}</tbody></table></div>}</div>
    <div className="dashboard-section"><h3>Camera-based hotspot analytics</h3><p className="section-note">Zones are defined in camera image space, not geographic locations.</p><HotspotGrid hotspots={hotspots} /></div>
    <div className="dashboard-section"><h3>Warning alert summary</h3>{warnings ? <div className="metrics"><div className="metric"><span>Total alerts</span><strong>{valueOrDash(warnings.total_alerts)}</strong></div><div className="metric"><span>Active alerts</span><strong>{valueOrDash(warnings.active_alerts)}</strong></div><div className="metric"><span>Resolved alerts</span><strong>{valueOrDash(warnings.resolved_alerts)}</strong></div></div> : <p className="muted">Warning summary unavailable.</p>}</div>
    <div className="dashboard-section dashboard-wide"><h3>Recent Near-Miss Candidate Events</h3>{events.length === 0 ? <p className="muted">No candidate near-miss events were reported.</p> : <div className="table-wrap"><table><thead><tr><th>Event ID</th><th>Video</th><th>Pedestrian</th><th>Vehicle</th><th>Class</th><th>Risk</th><th>Timestamp</th><th>Status</th></tr></thead><tbody>{events.map(event => <tr key={`recent-${event.event_id}`}><td>{valueOrDash(event.event_id)}</td><td>{valueOrDash(video?.video_filename)}</td><td>{valueOrDash(event.pedestrian_track_id)}</td><td>{valueOrDash(event.vehicle_track_id)}</td><td>{valueOrDash(event.vehicle_class)}</td><td>{valueOrDash(event.peak_risk_level)}</td><td>{valueOrDash(event.start_timestamp)}</td><td>{valueOrDash(event.event_status)}</td></tr>)}</tbody></table></div>}</div>
    {video && <div className="dashboard-section"><h3>Recent analysis information</h3><div className="metrics"><div className="metric"><span>Video</span><strong>{valueOrDash(video.video_filename)}</strong></div><div className="metric"><span>Processing status</span><strong>{valueOrDash(video.processing_status)}</strong></div><div className="metric"><span>Processed frames</span><strong>{valueOrDash(video.processed_frames)}</strong></div><div className="metric"><span>FPS</span><strong>{valueOrDash(video.fps)}</strong></div><div className="metric"><span>Duration (seconds)</span><strong>{valueOrDash(video.video_duration_seconds)}</strong></div><div className="metric"><span>Completed at</span><strong>{valueOrDash(video.analysis_timestamp)}</strong></div></div></div>}
  </div>;
}

export default function Dashboard() {
  const [latest, setLatest] = useState(readLatestAnalysis);
  const [result, setResult] = useState(null);
  const [state, setState] = useState('idle');
  const [message, setMessage] = useState('');
  const controllerRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    const load = () => {
      const saved = readLatestAnalysis();
      setLatest(saved);
      setResult(null);
      setMessage('');
      controllerRef.current?.abort();
      if (!saved) {
        setState('idle');
        return;
      }
      setState('loading');
      const controller = new AbortController();
      controllerRef.current = controller;
      getAnalysisResult(saved.analysis_id, controller.signal).then(payload => {
        if (cancelled) return;
        if (!payload || payload.analysis_id !== saved.analysis_id || payload.status !== 'completed' || !payload.result || typeof payload.result !== 'object') {
          throw new Error('The analysis result was not in the expected format.');
        }
        setResult(payload.result);
        setState('ready');
      }).catch(error => {
        if (cancelled || error.name === 'AbortError') return;
        setState('stale');
        setMessage(error.status === 404 ? 'This analysis is no longer available. The saved overview remains available below.' : 'Detailed analytics are temporarily unavailable. The saved overview remains available below.');
      });
    };
    load();
    const update = () => load();
    window.addEventListener('roadguard:analysis-completed', update);
    window.addEventListener('storage', update);
    return () => {
      cancelled = true;
      controllerRef.current?.abort();
      window.removeEventListener('roadguard:analysis-completed', update);
      window.removeEventListener('storage', update);
    };
  }, []);

  const summary = latest?.summary;
  return <section className="dashboard-page">
    <div className="dashboard-hero"><div><span className="eyebrow">INTELLIGENCE OVERVIEW</span><h2>Road Safety Intelligence</h2><p>Analyze road-user behavior, identify potential conflicts, and monitor camera-based safety indicators.</p></div><Link className="primary-action" to="/simulation">Analyze road video <span aria-hidden="true">→</span></Link></div>
    {state === 'loading' && <p className="loading-message" aria-live="polite">Loading detailed analysis…</p>}
    {state === 'stale' && <p className="stale-message" role="status">{message}</p>}
    <div className="overview-cards">
      <OverviewCard label="Total detections" value={summary?.detections_total} />
      <OverviewCard label="Pedestrian detections" value={summary?.pedestrian_detection_count} />
      <OverviewCard label="Vehicle detections" value={summary?.vehicle_detection_count} />
      <OverviewCard label="Interaction observations" value={summary?.interaction_observations} />
      <OverviewCard label="Near-miss candidate events" value={summary?.near_miss_candidate_events} />
      <OverviewCard label="Warning alerts" value={summary?.warning_alerts} />
    </div>
    {!latest && <div className="empty-state"><h3>No completed analysis</h3><p>Upload and complete a video analysis from the Simulation page to populate this dashboard.</p></div>}
    {latest && <div className="recent-analysis"><h3>Latest completed analysis</h3><div className="metrics"><div className="metric"><span>Original video</span><strong>{valueOrDash(latest.original_filename)}</strong></div><div className="metric"><span>Status</span><strong>{valueOrDash(latest.status)}</strong></div><div className="metric"><span>Completed at</span><strong>{valueOrDash(latest.completed_at)}</strong></div><div className="metric"><span>Processed frames</span><strong>{valueOrDash(summary?.frames_processed)}</strong></div></div></div>}
    {result && <div className="dashboard-section"><h3>Road safety overview</h3><div className="operator-metric-grid"><OperatorMetricCard label="HIGH-risk interactions" value={result.interaction_risk_summary?.risk_counts?.HIGH} tone="tone-red" /><OperatorMetricCard label="Near-miss candidates" value={result.near_miss_candidate_events?.length} tone="tone-amber" /><OperatorMetricCard label="Active warning alerts" value={result.warning_alert_summary?.active_alerts} tone="tone-red" /><OperatorMetricCard label="HIGH-risk camera zones" value={Array.isArray(result.camera_hotspot_summary?.zones) ? result.camera_hotspot_summary.zones.filter(zone => zone.severity === 'HIGH').length : null} tone="tone-violet" /></div></div>}
    {result && <DashboardDetails result={result} />}
    {latest && state === 'stale' && <p className="muted">Detailed event, risk, hotspot, and warning sections require the analysis result to be available from the backend.</p>}
  </section>;
}
