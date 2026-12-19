import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import mongoose from 'mongoose';
import pinoHttp from 'pino-http';
import { Event } from './models/event.js';
import { calculateRisk } from './services/risk.js';
import { createAnalysisJobsRouter } from './routes/analysis-jobs.js';

const app = express();
app.use(cors());
app.use(express.json({ limit: '1mb' }));
app.use(pinoHttp());
app.use('/api/analysis-jobs', createAnalysisJobsRouter());

app.get('/api/health', (_req, res) => res.json({ status: 'ok', service: 'roadguard-api' }));
app.post('/api/auth/login', (req, res) => {
  if (!req.body?.email || !req.body?.password) return res.status(400).json({ error: 'email and password are required' });
  return res.status(501).json({ error: 'Authentication provider is not configured for this deployment' });
});
app.post('/api/risk', (req, res) => {
  if (typeof req.body?.distanceMeters !== 'number' || typeof req.body?.vehicleSpeedKph !== 'number') return res.status(400).json({ error: 'distanceMeters and vehicleSpeedKph must be numbers' });
  return res.json(calculateRisk(req.body));
});
app.post('/api/events', async (req, res, next) => {
  try {
    const { type, source, risk, ttcSeconds, location } = req.body || {};
    if (!['collision-risk', 'near-miss'].includes(type) || !['simulated', 'video-derived', 'sensor'].includes(source) || !['low', 'medium', 'high', 'critical'].includes(risk)) return res.status(400).json({ error: 'invalid event type, source, or risk' });
    if (mongoose.connection.readyState !== 1) return res.status(503).json({ error: 'MongoDB is not connected' });
    const event = await Event.create({ type, source, risk, ttcSeconds, location });
    return res.status(201).json(event);
  } catch (error) { return next(error); }
});
app.get('/api/analytics/summary', async (_req, res, next) => {
  try {
    if (mongoose.connection.readyState !== 1) return res.json({ total: 0, byRisk: {}, source: 'no-database' });
    const rows = await Event.aggregate([{ $group: { _id: '$risk', count: { $sum: 1 } } }]);
    return res.json({ total: rows.reduce((sum, row) => sum + row.count, 0), byRisk: Object.fromEntries(rows.map(row => [row._id, row.count])) });
  } catch (error) { return next(error); }
});
app.get('/api/reports/near-misses', async (_req, res, next) => {
  try {
    if (mongoose.connection.readyState !== 1) return res.status(503).json({ error: 'MongoDB is not connected' });
    return res.json(await Event.find({ type: 'near-miss' }).sort({ createdAt: -1 }).limit(100).lean());
  } catch (error) { return next(error); }
});
app.use((error, _req, res, _next) => { console.error(error); res.status(500).json({ error: 'internal server error' }); });

const port = Number(process.env.PORT) || 4000;
if (process.env.NODE_ENV !== 'test') {
  if (process.env.MONGODB_URI) mongoose.connect(process.env.MONGODB_URI).catch(error => console.error('MongoDB connection failed', error.message));
  app.listen(port, () => console.log(`ROADGUARD API listening on ${port}`));
}
export default app;
