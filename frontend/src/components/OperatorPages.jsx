import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { downloadAnalysisArtifact, getAnalysisResult } from '../services/analysisApi.js';
import { readLatestAnalysis } from '../services/analysisStorage.js';
import { ResultView, TrajectoryVisualization } from './VideoAnalysisPanel.jsx';

function valueOrUnavailable(value) {
  return value === undefined || value === null ? 'Unavailable' : value;
}

function useLatestResult() {
  const [latest, setLatest] = useState(readLatestAnalysis);
  const [result, setResult] = useState(null);
  const [state, setState] = useState('loading');
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    const load = () => {
      const saved = readLatestAnalysis();
      setLatest(saved);
      setResult(null);
      setError('');
      if (!saved) {
        setState('empty');
        return;
      }
      setState('loading');
      getAnalysisResult(saved.analysis_id).then(payload => {
        if (cancelled) return;
        if (!payload?.result || payload.status !== 'completed') throw new Error('The completed analysis result is unavailable.');
        setResult(payload.result);
        setState('ready');
      }).catch(requestError => {
        if (cancelled) return;
        setState('unavailable');
        setError(requestError.status === 404 ? 'This analysis has expired or is no longer available.' : 'Detailed analysis data is temporarily unavailable.');
      });
    };
    load();
    window.addEventListener('roadguard:analysis-completed', load);
    return () => {
      cancelled = true;
      window.removeEventListener('roadguard:analysis-completed', load);
    };
  }, []);

  return { latest, result, state, error };
}

function PageState({ state, error, children }) {
  if (state === 'loading') return <p className="loading-message" aria-live="polite">Loading the latest completed analysis…</p>;
  if (state === 'empty') return <div className="empty-state"><h3>No completed analysis</h3><p>Complete a video analysis from the Simulation page to populate this operator view.</p><Link className="primary-action" to="/simulation">Open simulation</Link></div>;
  if (state === 'unavailable') return <div className="stale-message" role="status"><h3>Analysis unavailable</h3><p>{error}</p><p>The backend currently exposes the latest completed analysis only; historical records are not available after expiry or restart.</p></div>;
  return children;
}

function MetricCard({ label, value, tone = '' }) {
  return <article className={`operator-metric ${tone}`}><span>{label}</span><strong>{valueOrUnavailable(value)}</strong></article>;
}

function RiskSummary({ interaction }) {
  const counts = interaction?.risk_counts || {};
  return <div className="operator-risk-grid">{['HIGH', 'MEDIUM', 'LOW'].map(level => <MetricCard key={level} label={`${level} observations`} value={counts[level]} tone={`risk-${level.toLowerCase()}`} />)}</div>;
}

function HotspotSummary({ hotspots }) {
  const zones = Array.isArray(hotspots?.zones) ? hotspots.zones : [];
  const highest = zones.reduce((current, zone) => (zone.event_count || 0) > (current?.event_count || 0) ? zone : current, null);
  if (!zones.length) return <p className="muted">No camera-based hotspot zones are available.</p>;
  return <><p className="section-note">Camera-based hotspot zones — image-space regions, not geographic locations.</p><div className="hotspot-grid">{zones.map(zone => <div className={`hotspot-cell severity-${String(zone.severity || 'NONE').toLowerCase()} ${highest?.zone_id === zone.zone_id ? 'hotspot-highlight' : ''}`} key={zone.zone_id}><strong>{zone.zone_id || 'Unnamed zone'}</strong><span>{valueOrUnavailable(zone.event_count)} candidate events</span><small>{zone.severity || 'Severity unavailable'}</small></div>)}</div></>;
}

export function AnalyticsPage() {
  const { latest, result, state, error } = useLatestResult();
  const interaction = result?.interaction_risk_summary;
  const events = Array.isArray(result?.near_miss_candidate_events) ? result.near_miss_candidate_events : [];
  const highRiskEvents = events.filter(event => event.peak_risk_level === 'HIGH');
  return <section className="operator-page">
    <div className="page-intro"><span className="eyebrow">OPERATOR ANALYTICS</span><h2>Conflict and hotspot analytics</h2><p>Investigate video-derived interactions and camera-image safety indicators from the latest completed analysis.</p></div>
    <PageState state={state} error={error}>{result && <>
      <div className="operator-metric-grid">
        <MetricCard label="Interaction observations" value={interaction?.total_interaction_observations} tone="tone-blue" />
        <MetricCard label="HIGH-risk observations" value={interaction?.risk_counts?.HIGH} tone="tone-red" />
        <MetricCard label="MEDIUM-risk observations" value={interaction?.risk_counts?.MEDIUM} tone="tone-amber" />
        <MetricCard label="Near-miss candidate events" value={events.length} tone="tone-violet" />
      </div>
      <div className="operator-columns">
        <div className="dashboard-section"><h3>Risk distribution</h3><RiskSummary interaction={interaction} /></div>
        <div className="dashboard-section"><h3>Camera hotspot summary</h3><HotspotSummary hotspots={result.camera_hotspot_summary} /></div>
      </div>
      <div className="dashboard-section"><h3>High-Risk Conflict Visualization</h3><p className="section-note">Event-specific source frames and bounding-box evidence are not exposed by the current API contract. Available candidate-event records and image-space trajectories are shown without inventing a conflict point.</p>{highRiskEvents.length ? <div className="event-card-list">{highRiskEvents.map(event => <article className="event-card" key={event.event_id}><strong>{event.event_id}</strong><span>Near-miss candidate · {event.vehicle_class}</span><span>P{event.pedestrian_track_id} / V{event.vehicle_track_id} · {valueOrUnavailable(event.start_timestamp)}s</span><span>Minimum estimated TTC: {valueOrUnavailable(event.minimum_estimated_time_to_conflict)}</span></article>)}</div> : <p className="muted">No HIGH-risk candidate events were returned.</p>}</div>
      <TrajectoryVisualization result={result} />
      <div className="dashboard-section"><h3>Latest analysis scope</h3><p className="section-note">{latest?.original_filename || 'Video'} is the only analysis currently available to the frontend. Cross-video historical comparisons are unavailable.</p></div>
    </>}</PageState>
  </section>;
}

export function WarningCenterPage() {
  const { result, state, error } = useLatestResult();
  const warnings = result?.warning_alert_summary;
  const alerts = Array.isArray(warnings?.alerts) ? warnings.alerts : [];
  return <section className="operator-page">
    <div className="page-intro"><span className="eyebrow">WARNING MANAGEMENT</span><h2>Warning center</h2><p>Review generated video-derived warning alerts. Operator acknowledgement actions are unavailable because the backend exposes a read-only alert lifecycle.</p></div>
    <PageState state={state} error={error}>{warnings && <>
      <div className="operator-metric-grid">
        <MetricCard label="Total generated alerts" value={warnings.total_alerts} tone="tone-blue" />
        <MetricCard label="Active alerts" value={warnings.active_alerts} tone="tone-red" />
        <MetricCard label="Resolved alerts" value={warnings.resolved_alerts} tone="tone-green" />
        <MetricCard label="HIGH-risk alerts" value={warnings.alerts_by_risk_level?.HIGH} tone="tone-amber" />
      </div>
      <div className="dashboard-section"><h3>Generated alert lifecycle</h3>{alerts.length ? <div className="table-wrap"><table><thead><tr><th>Alert ID</th><th>Pedestrian</th><th>Vehicle</th><th>Class</th><th>Risk</th><th>First detected</th><th>Last updated</th><th>Status</th></tr></thead><tbody>{alerts.map(alert => <tr key={alert.alert_id}><td>{valueOrUnavailable(alert.alert_id)}</td><td>{valueOrUnavailable(alert.pedestrian_track_id)}</td><td>{valueOrUnavailable(alert.vehicle_track_id)}</td><td>{valueOrUnavailable(alert.vehicle_class)}</td><td>{valueOrUnavailable(alert.peak_risk_level)}</td><td>{valueOrUnavailable(alert.event_timestamp)}</td><td>{valueOrUnavailable(alert.last_updated_timestamp)}</td><td>{valueOrUnavailable(alert.status)}</td></tr>)}</tbody></table></div> : <p className="muted">No generated warning alerts were returned.</p>}</div>
    </>}</PageState>
  </section>;
}

export function ReportsPage() {
  const { latest, result, state, error } = useLatestResult();
  const [downloading, setDownloading] = useState('');
  const [downloadError, setDownloadError] = useState('');
  async function download(kind, path) {
    if (!latest?.analysis_id) return;
    setDownloading(kind);
    setDownloadError('');
    try {
      const artifact = await downloadAnalysisArtifact(latest.analysis_id, path);
      const url = URL.createObjectURL(artifact.blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = artifact.filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (downloadRequestError) {
      setDownloadError(downloadRequestError?.message || 'The requested report could not be downloaded.');
    } finally {
      setDownloading('');
    }
  }
  return <section className="operator-page">
    <div className="page-intro"><span className="eyebrow">REPORT CENTER</span><h2>Reports</h2><p>Inspect the latest generated analysis report and download its existing artifacts.</p></div>
    <PageState state={state} error={error}>{result && <>
      <div className="dashboard-section"><h3>Latest report</h3><div className="metrics"><div className="metric"><span>Video</span><strong>{valueOrUnavailable(latest?.original_filename)}</strong></div><div className="metric"><span>Analysis ID</span><strong className="break-word">{valueOrUnavailable(latest?.analysis_id)}</strong></div><div className="metric"><span>Completed</span><strong>{valueOrUnavailable(latest?.completed_at)}</strong></div></div><div className="download-actions"><button type="button" onClick={() => download('json', 'reports/json')} disabled={downloading !== ''}>{downloading === 'json' ? 'Preparing…' : 'Download JSON report'}</button><button type="button" onClick={() => download('events', 'reports/candidate-events-csv')} disabled={downloading !== ''}>{downloading === 'events' ? 'Preparing…' : 'Candidate-events CSV'}</button><button type="button" onClick={() => download('hotspots', 'reports/hotspot-zones-csv')} disabled={downloading !== ''}>{downloading === 'hotspots' ? 'Preparing…' : 'Hotspot-zones CSV'}</button><button type="button" onClick={() => download('video', 'annotated-video')} disabled={downloading !== ''}>{downloading === 'video' ? 'Preparing…' : 'Annotated video'}</button></div>{downloadError && <p className="stale-message" role="alert">{downloadError}</p>}</div>
      <ResultView result={result} />
    </>}</PageState>
  </section>;
}
