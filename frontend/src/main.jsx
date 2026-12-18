import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom';
import './styles.css';

const api = import.meta.env.VITE_API_URL || 'http://localhost:4000/api';
function Dashboard() { return <section><h2>Dashboard</h2><p>Operational overview for pedestrian–vehicle conflict prevention.</p><div className="cards"><article>Live monitoring<br /><strong>Ready</strong></article><article>Risk engine<br /><strong>Configured</strong></article><article>Data source<br /><strong>Simulated</strong></article></div></section>; }
function Simulation() {
  const [speed, setSpeed] = useState(36); const [distance, setDistance] = useState(10); const [result, setResult] = useState(null); const [error, setError] = useState('');
  async function run() { setError(''); try { const response = await fetch(`${api}/risk`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vehicleSpeedKph: Number(speed), distanceMeters: Number(distance) }) }); if (!response.ok) throw new Error('Risk service unavailable'); setResult(await response.json()); } catch (e) { setError(e.message); } }
  return <section><h2>Road simulation</h2><p>All values on this page are simulated, not sensor readings.</p><label>Vehicle speed (km/h)<input type="number" value={speed} onChange={e => setSpeed(e.target.value)} /></label><label>Distance to pedestrian (m)<input type="number" value={distance} onChange={e => setDistance(e.target.value)} /></label><button onClick={run}>Calculate risk</button>{error && <p className="error">{error}</p>}{result && <pre>{JSON.stringify(result, null, 2)}</pre>}</section>;
}
function App() { return <><header><h1>ROADGUARD</h1><nav><Link to="/">Dashboard</Link><Link to="/monitoring">Live monitoring</Link><Link to="/simulation">Simulation</Link><Link to="/warnings">Warning center</Link><Link to="/analytics">Analytics</Link><Link to="/reports">Reports</Link></nav></header><main><Routes><Route path="/" element={<Dashboard />} /><Route path="/simulation" element={<Simulation />} /><Route path="*" element={<section><h2>Module ready</h2><p>This operator module is connected to the shared navigation and API boundary.</p></section>} /></Routes></main></>; }
createRoot(document.getElementById('root')).render(<BrowserRouter><App /></BrowserRouter>);
