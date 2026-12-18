import mongoose from 'mongoose';
const eventSchema = new mongoose.Schema({
  type: { type: String, enum: ['collision-risk', 'near-miss'], required: true },
  source: { type: String, enum: ['simulated', 'video-derived', 'sensor'], required: true },
  risk: { type: String, enum: ['low', 'medium', 'high', 'critical'], required: true },
  ttcSeconds: { type: Number, min: 0 },
  location: { lat: Number, lng: Number },
  createdAt: { type: Date, default: Date.now }
});
export const Event = mongoose.model('Event', eventSchema);
