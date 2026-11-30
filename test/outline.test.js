import { test } from 'node:test';
import assert from 'node:assert/strict';
import { guidedFilter } from '../src/shared/imageMath.js';
import { refineMask, smoothstep } from '../src/sender/depthMath.js';
import { tiltPoint, uprightWallPoint } from '../src/receiver/viewGeometry.js';

test('guidedFilter moves a blocky outline onto the real edge in the picture', () => {
  const width = 64;
  const height = 32;
  const guide = new Float32Array(width * height);
  const mask = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      guide[y * width + x] = x < 30 ? 0.15 : 0.85; // a dark shirt against a light wall, edge at x = 30
      mask[y * width + x] = x < 30 + ((y >> 2) % 2 ? 4 : -3) ? 1 : 0; // the outline model's edge: blocky, off by 3–4 px
    }
  }
  const refined = guidedFilter(guide, mask, width, height, 6, 0.002);
  for (let y = 4; y < height - 4; y++) {
    assert.ok(refined[y * width + 26] > 0.7, `inside, row ${y}: ${refined[y * width + 26]}`);
    assert.ok(refined[y * width + 33] < 0.3, `outside, row ${y}: ${refined[y * width + 33]}`);
  }
});

test('refineMask steadies the outline over time but lets real movement through', () => {
  const width = 8;
  const height = 1;
  const previous = new Float32Array([1, 1, 1, 1, 0, 0, 0, 0]);
  const mask = new Float32Array([1, 1, 1, 0.8, 0.2, 0, 1, 0]); // a small wobble at the edge, and a jump at x = 6
  const out = refineMask({ mask, luma: null, width, height, previous });
  assert.ok(out[3] > 0.8 && out[3] < 1, `wobble calmed: ${out[3]}`);
  assert.ok(out[4] > 0 && out[4] < 0.2, `wobble calmed: ${out[4]}`);
  assert.equal(out[6], 1, 'real movement passes straight through');
  assert.equal(smoothstep(0.35, 0.65, 0.5), 0.5);
});

test('uprightWallPoint: every row of the room lands on one vertical wall once the scene is stood upright', () => {
  const view = { P: 55, tanX: 0.637, tanY: 0.358 };
  const look = { relief: 55 };
  for (const tilt of [0, 0.15, -0.12]) {
    const depths = [];
    for (let v = -0.1; v <= 1.1; v += 0.05) depths.push(tiltPoint(uprightWallPoint(0.3, v, view, look, tilt, 2), tilt).z);
    const spread = Math.max(...depths) - Math.min(...depths);
    assert.ok(spread < 1e-6, `tilt ${tilt}: wall depth varies by ${spread} cm`);
    assert.ok(Math.abs(depths[0] - Math.cos(tilt) * -55) < 1e-6);
  }
});
