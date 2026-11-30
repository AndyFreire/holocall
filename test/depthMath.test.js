import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fillHoles, syntheticPersonMask } from '../src/sender/depthMath.js';

test('fillHoles paints holes from their surroundings', () => {
  const width = 32;
  const height = 16;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const keep = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const hole = x >= 12 && x < 20 && y >= 4 && y < 12;
      keep[i] = hole ? 0 : 255;
      // Left half red, right half blue; the hole is black until filled.
      rgba.set(hole ? [0, 0, 0, 255] : x < 16 ? [200, 0, 0, 255] : [0, 0, 200, 255], i * 4);
    }
  }
  fillHoles(rgba, keep, width, height);
  const at = (x, y) => Array.from(rgba.subarray((y * width + x) * 4, (y * width + x) * 4 + 3));
  assert.ok(at(12, 8)[0] > 100 && at(12, 8)[2] < 100, `left edge of the hole is reddish: ${at(12, 8)}`);
  assert.ok(at(19, 8)[2] > 100 && at(19, 8)[0] < 100, `right edge is bluish: ${at(19, 8)}`);
  assert.deepEqual(at(0, 0), [200, 0, 0], 'known pixels untouched');
});

test('the test mask is a head and shoulders', () => {
  const mask = syntheticPersonMask(64, 48);
  assert.equal(mask[Math.round(0.42 * 48) * 64 + 32], 1, 'face is person');
  assert.equal(mask[47 * 64 + 32], 1, 'chest at the bottom is person');
  assert.equal(mask[0], 0, 'corner is room');
});

test('fillHoles is smooth: no blocks or steps across a big hole', () => {
  const width = 96;
  const height = 64;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const keep = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const hole = x >= 20 && x < 76 && y >= 10 && y < 60;
      keep[i] = hole ? 0 : 255;
      const g = Math.round((x / (width - 1)) * 240); // a smooth left-to-right ramp around it
      rgba.set(hole ? [0, 0, 0, 255] : [g, 100, 240 - g, 255], i * 4);
    }
  }
  fillHoles(rgba, keep, width, height);
  let steepest = 0;
  for (let y = 10; y < 60; y++) {
    for (let x = 21; x < 76; x++) {
      const i = (y * width + x) * 4;
      steepest = Math.max(steepest, Math.abs(rgba[i] - rgba[i - 4]), Math.abs(rgba[i] - rgba[i - width * 4]));
    }
  }
  assert.ok(steepest <= 8, `largest step between neighbors in the fill: ${steepest}`);
  const middle = (35 * width + 48) * 4;
  assert.ok(Math.abs(rgba[middle] - 120) < 40, `the middle continues the ramp: ${rgba[middle]}`);
});
