import test from 'node:test';
import assert from 'node:assert/strict';
import { calculateRisk } from '../src/services/risk.js';
test('classifies a short TTC as critical', () => {
  const result = calculateRisk({ vehicleSpeedKph: 36, distanceMeters: 10 });
  assert.equal(result.risk, 'critical');
  assert.equal(result.ttcSeconds, 1);
});
test('handles stationary vehicles without division by zero', () => {
  assert.equal(calculateRisk({ vehicleSpeedKph: 0, distanceMeters: 5 }).ttcSeconds, Infinity);
});
