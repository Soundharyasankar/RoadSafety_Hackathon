export function calculateRisk({ vehicleSpeedKph = 0, distanceMeters = Infinity, closingSpeedMps = null, pedestrianMoving = true, thresholds = {} }) {
  const speedMps = Math.max(0, Number(vehicleSpeedKph) || 0) / 3.6;
  const closing = closingSpeedMps == null ? speedMps : Math.max(0, Number(closingSpeedMps) || 0);
  const distance = Math.max(0, Number(distanceMeters));
  const ttcSeconds = closing > 0 ? distance / closing : Infinity;
  const caution = Number(thresholds.cautionSeconds) || 5;
  const critical = Number(thresholds.criticalSeconds) || 2;
  const risk = !Number.isFinite(ttcSeconds) ? 'low' : ttcSeconds <= critical ? 'critical' : ttcSeconds <= caution ? 'high' : pedestrianMoving ? 'medium' : 'low';
  return { speedMps, ttcSeconds, risk, source: 'simulated' };
}
