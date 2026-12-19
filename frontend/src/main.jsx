import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation } from 'react-router-dom';
import Dashboard from './components/Dashboard.jsx';
import VideoAnalysisPanel from './components/VideoAnalysisPanel.jsx';
import { AnalyticsPage, ReportsPage, WarningCenterPage } from './components/OperatorPages.jsx';
import { API_BASE_URL } from './services/analysisApi.js';
import { persistCompletedAnalysis } from './services/analysisStorage.js';
import './styles.css';

function Simulation() {
  const [speed, setSpeed] = useState(36);
  const [distance, setDistance] = useState(10);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  async function run() {
    setError('');
    try {
      const response = await fetch(`${API_BASE_URL}/risk`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ vehicleSpeedKph: Number(speed), distanceMeters: Number(distance) })
      });
      if (!response.ok) throw new Error('Risk service unavailable');
      setResult(await response.json());
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  function saveCompletedAnalysis(job) {
    persistCompletedAnalysis(job);
    window.dispatchEvent(new Event('roadguard:analysis-completed'));
  }

  return <section>
    <h2>Road simulation and video analysis</h2>
    <p>Simulation values are not sensor readings. Uploaded video results are video-derived and use image-space risk estimation.</p>
    <div className="simulation-card">
      <h3>Simulated risk calculation</h3>
      <label>Vehicle speed (km/h)<input type="number" value={speed} onChange={event => setSpeed(event.target.value)} /></label>
      <label>Distance to pedestrian (m)<input type="number" value={distance} onChange={event => setDistance(event.target.value)} /></label>
      <button type="button" onClick={run}>Calculate simulated risk</button>
      {error && <p className="error" role="alert">{error}</p>}
      {result && <pre>{JSON.stringify(result, null, 2)}</pre>}
    </div>
    <VideoAnalysisPanel onCompleted={saveCompletedAnalysis} />
  </section>;
}

function NavigationIcon({ name }) {
  const paths = {
    dashboard: <><rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" /></>,
    simulation: <><rect x="3" y="5" width="18" height="14" rx="2" /><path d="m10 9 5 3-5 3V9Z" /></>,
    warnings: <><path d="m12 3 9 16H3L12 3Z" /><path d="M12 9v4M12 16h.01" /></>,
    analytics: <><path d="M4 19V5M4 19h17" /><path d="m7 15 4-4 3 2 5-6" /></>,
    reports: <><path d="M6 3h9l4 4v14H6z" /><path d="M15 3v5h5M9 12h6M9 16h6" /></>
  };
  return <svg className="nav-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}

function App() {
  const location = useLocation();
  const pages = {
    '/': ['Dashboard', 'Report-driven overview of completed video analyses'],
    '/simulation': ['Simulation workspace', 'Run a simulation or analyze a road video'],
    '/warnings': ['Warning center', 'Safety alert management module'],
    '/analytics': ['Analytics', 'Road-safety analytics module'],
    '/reports': ['Reports', 'Analysis report module']
  };
  const [pageTitle, pageDescription] = pages[location.pathname] || ['Operator module', 'ROADGUARD intelligence platform'];
  const navigation = [
    ['/', 'Dashboard', 'dashboard'],
    ['/simulation', 'Simulation', 'simulation'],
    ['/warnings', 'Warning center', 'warnings'],
    ['/analytics', 'Analytics', 'analytics'],
    ['/reports', 'Reports', 'reports']
  ];
  return <div className="app-shell">
    <aside className="sidebar">
      <Link className="brand" to="/"><span className="brand-mark">R</span><span><strong>ROADGUARD</strong><small>Safety intelligence</small></span></Link>
      <div className="sidebar-label">WORKSPACE</div>
      <nav className="side-nav">{navigation.map(([path, label, icon]) => <NavLink key={path} to={path} className={({ isActive }) => isActive ? 'nav-item active' : 'nav-item'}><span className="nav-icon"><NavigationIcon name={icon} /></span><span>{label}</span></NavLink>)}</nav>
      <div className="sidebar-footer"><span className="status-dot" /> Express API configured</div>
    </aside>
    <div className="app-content">
      <header className="topbar"><div><span className="eyebrow">ROADGUARD / {pageTitle.toUpperCase()}</span><h1>{pageTitle}</h1><p>{pageDescription}</p></div><div className="service-state"><span className="status-dot" /> API boundary configured</div></header>
      <main><Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/simulation" element={<Simulation />} />
        <Route path="/warnings" element={<WarningCenterPage />} />
        <Route path="/analytics" element={<AnalyticsPage />} />
        <Route path="/reports" element={<ReportsPage />} />
        <Route path="*" element={<section className="module-placeholder"><span className="eyebrow">MODULE STATUS</span><h2>Module ready</h2><p>This operator module is connected to the shared navigation and API boundary.</p></section>} />
      </Routes></main>
    </div>
  </div>;
}

createRoot(document.getElementById('root')).render(<BrowserRouter><App /></BrowserRouter>);
