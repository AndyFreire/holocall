import { test } from 'node:test';
import assert from 'node:assert/strict';
import { cameraTangents, containFovDeg, depthZ, homeView, pixelPosition, relativeDistance, tiltPoint } from '../src/receiver/viewGeometry.js';
import { ENCODED_FACE, encodeDistance } from '../src/shared/protocol.js';

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;
const look = { relief: 55, farthest: 4, pop: 16.5 };

test('camera tangents follow the long side', () => {
  const wide = cameraTangents(4 / 3, 65);
  assert.ok(close(wide.tanX, Math.tan((32.5 * Math.PI) / 180)));
  assert.ok(close(wide.tanY, wide.tanX * 0.75));
  const tall = cameraTangents(3 / 4, 65);
  assert.ok(close(tall.tanY, wide.tanX));
});

test('from the home view you see the plain video: every pixel stays on its camera ray', () => {
  const view = homeView(4 / 3, 65);
  const eye = { x: 0, y: 0, z: view.P };
  const slope = (p) => [(p.x - eye.x) / (eye.z - p.z), (p.y - eye.y) / (eye.z - p.z)];
  for (const [u, v] of [[0.1, 0.9], [0.5, 0.5], [0.8, 0.3]]) {
    const [ax, ay] = slope(pixelPosition(u, v, 0, view));
    const [bx, by] = slope(pixelPosition(u, v, -40, view));
    assert.ok(close(ax, bx) && close(ay, by), `pixel ${u},${v} moved sideways`);
  }
});

test('the home view shows the whole picture, like a normal video call', () => {
  const view = homeView(16 / 9, 65);
  // A 16:10 window is taller than 16:9: the picture's width fits, nothing is cropped.
  const laptop = Math.tan((containFovDeg(view, 16 / 10) * Math.PI) / 360);
  assert.ok(close(laptop * (16 / 10), view.tanX));
  assert.ok(laptop >= view.tanY);
  // A very wide window: the picture's height fits.
  const wide = Math.tan((containFovDeg(view, 21 / 9) * Math.PI) / 360);
  assert.ok(close(wide, view.tanY));
});

test('the face sits at z = 0', () => {
  assert.equal(depthZ(relativeDistance(ENCODED_FACE), look), 0);
});

test('depth is in proportion (shapes and wall tilts stay true), capped at `farthest`', () => {
  assert.ok(close(depthZ(1.05, look), -55 * 0.05), 'shoulders 5% farther: 5% of the relief behind');
  assert.ok(close(depthZ(3, look), -110), 'a wall 3× as far: 2 face-distances behind');
  assert.equal(depthZ(8, look), depthZ(4, look), 'capped');
  // Equal steps in distance give equal steps in depth: a slanted wall stays a straight slant.
  assert.ok(close(depthZ(2.5, look) - depthZ(2, look), depthZ(3, look) - depthZ(2.5, look)));
});

test('things nearer than the face pop out, but only a little', () => {
  assert.ok(depthZ(0.9, look) > 0);
  assert.equal(depthZ(0.5, look), 16.5, 'a phone held up close is capped');
});

test('depth 0 is flat video', () => {
  assert.equal(Math.abs(depthZ(3, { ...look, relief: 0 })), 0);
  assert.equal(Math.abs(depthZ(0.7, { ...look, relief: 0 })), 0);
});

test('relative distance from gray levels', () => {
  assert.ok(close(relativeDistance(ENCODED_FACE), 1));
  assert.ok(close(relativeDistance(encodeDistance(1.5)), 1.5));
  assert.ok(close(relativeDistance(encodeDistance(0.45)), 0.45), 'a hand held close');
  assert.ok(encodeDistance(0.45) > ENCODED_FACE && ENCODED_FACE > encodeDistance(1.5), 'brighter = nearer');
  assert.ok(close(relativeDistance(0), 1.6), 'far is capped');
  assert.ok(close(relativeDistance(1), 0.4), 'near is capped');
});

test('tiltPoint turns around the face: positive tips the top toward you', () => {
  const top = tiltPoint({ x: 1, y: 10, z: 0 }, 0.2);
  assert.ok(top.z > 0 && close(top.x, 1));
  assert.ok(close(Math.hypot(top.y, top.z), 10), 'distance from the axis is kept');
});
