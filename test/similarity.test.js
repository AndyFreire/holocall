import { test } from 'node:test';
import assert from 'node:assert/strict';
import { applySimilarity, fitSimilarity } from '../src/sender/similarity.js';

test('fitSimilarity recovers a rotation, scale and shift', () => {
  let seed = 3;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const from = Float64Array.from({ length: 60 }, random);
  // A known transform: 35° about a tilted axis, ×2.5, shifted.
  const axis = [0.3, 0.8, -0.5].map((v, _, all) => v / Math.hypot(...all));
  const angle = 0.61;
  const [w, x, y, z] = [Math.cos(angle / 2), ...axis.map((v) => v * Math.sin(angle / 2))];
  const truth = {
    scale: 2.5,
    rotation: [
      w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (y * x + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
      2 * (z * x - w * y), 2 * (z * y + w * x), w * w - x * x - y * y + z * z,
    ],
    translation: [4, -2, 7],
  };
  const to = applySimilarity(truth, from, new Float64Array(from.length));
  const fit = fitSimilarity(from, to);
  assert.ok(Math.abs(fit.scale - 2.5) < 1e-6, `scale ${fit.scale}`);
  for (let k = 0; k < 9; k++) assert.ok(Math.abs(fit.rotation[k] - truth.rotation[k]) < 1e-6);
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(fit.translation[k] - truth.translation[k]) < 1e-6);
  // A half turn (the canonical face's y-up, z-toward-you to the picture's y-down, z-away) works too.
  const flipped = Float64Array.from(from, (v, i) => (i % 3 === 0 ? v : -v));
  const flip = fitSimilarity(from, flipped);
  assert.ok(Math.abs(flip.rotation[0] - 1) < 1e-6 && Math.abs(flip.rotation[4] + 1) < 1e-6 && Math.abs(flip.rotation[8] + 1) < 1e-6);
});
