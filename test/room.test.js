import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BackgroundModel, closeMask, composeRoom, dilateMask, erodeMask, MaskPolarity, maskAround } from '../src/sender/depthMath.js';
import { boxBlur } from '../src/shared/imageMath.js';

// ── Person mask helpers ──────────────────────────────────────────────────

function naiveDilate(mask, width, height, radius) {
  const out = new Float32Array(mask.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let best = -Infinity;
      for (let j = Math.max(0, y - radius); j <= Math.min(height - 1, y + radius); j++) {
        for (let i = Math.max(0, x - radius); i <= Math.min(width - 1, x + radius); i++) best = Math.max(best, mask[j * width + i]);
      }
      out[y * width + x] = best;
    }
  }
  return out;
}

test('dilateMask matches a straightforward window maximum, for any radius', () => {
  const width = 37;
  const height = 23;
  const mask = new Float32Array(width * height).map((_, i) => ((i * 7919) % 101) / 100);
  for (const radius of [0, 1, 2, 5, 11, 30]) {
    assert.deepEqual(Array.from(dilateMask(mask, width, height, radius)), Array.from(naiveDilate(mask, width, height, radius)), `radius ${radius}`);
  }
});

test('closeMask fills a small hole in the person without growing the outline', () => {
  const width = 60;
  const height = 60;
  const mask = new Float32Array(width * height);
  for (let y = 10; y < 50; y++) for (let x = 10; x < 50; x++) mask[y * width + x] = 1;
  for (let y = 28; y < 32; y++) for (let x = 28; x < 32; x++) mask[y * width + x] = 0; // a 4×4 hole (pattern on a shirt)
  const closed = closeMask(mask, width, height, 3);
  assert.equal(closed[30 * width + 30], 1, 'hole filled');
  assert.equal(closed[5 * width + 30], 0, 'outside stays outside');
  assert.equal(closed[30 * width + 9], 0, 'outline not grown');
  assert.equal(closed[30 * width + 10], 1, 'edge kept');
  const eroded = erodeMask(mask, width, height, 2);
  assert.equal(eroded[30 * width + 11], 0);
  assert.equal(eroded[20 * width + 20], 1);
});

test('MaskPolarity ignores single odd frames but follows a model that is consistently the other way round', () => {
  const polarity = new MaskPolarity({ votes: 8 });
  // Normal frames, with one glitch (glare on glasses) in the middle: never flipped.
  for (const value of [0.9, 0.95, 0.1, 0.9, 0.92]) assert.equal(polarity.update(value), false);
  assert.equal(polarity.update(null), false, 'no face: keep the verdict');
  // A model that reports background: flips only after 8 frames in a row.
  let flipped = false;
  for (let i = 0; i < 7; i++) flipped = polarity.update(0.05);
  assert.equal(flipped, false);
  assert.equal(polarity.update(0.05), true);
  assert.equal(polarity.update(0.05), true, 'stays flipped while the model keeps reporting background');
});

test('MaskPolarity: the room only learns once the outline is confirmed, and starts over after a flip', () => {
  const polarity = new MaskPolarity({ votes: 3, settleAfter: 2, faceless: 4 });
  assert.equal(polarity.trusted, false);
  polarity.update(0.9);
  assert.equal(polarity.trusted, false);
  polarity.update(0.9);
  assert.equal(polarity.trusted, true);
  polarity.update(0.1);
  assert.equal(polarity.trusted, false, 'something disagrees right now');
  polarity.update(0.1);
  polarity.update(0.1);
  assert.equal(polarity.flipped, true);
  assert.equal(polarity.epoch, 1);
  assert.equal(polarity.trusted, false, 'must be confirmed again after a flip');
  polarity.update(0.1);
  polarity.update(0.1);
  assert.equal(polarity.trusted, true);
  // No face at all (e.g. the face finder is unavailable): trusted after a while.
  const faceless = new MaskPolarity({ faceless: 4 });
  for (let i = 0; i < 3; i++) faceless.update(null);
  assert.equal(faceless.trusted, false);
  faceless.update(null);
  assert.equal(faceless.trusted, true);
});

test('maskAround averages the mask in a disk around the eyes', () => {
  const width = 40;
  const height = 30;
  const mask = new Float32Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < 20; x++) mask[y * width + x] = 1;
  assert.equal(maskAround(mask, width, height, { u: 0.25, v: 0.5, r: 0.2 }), 1);
  assert.equal(maskAround(mask, width, height, { u: 0.8, v: 0.5, r: 0.2 }), 0);
});

// ── Learning the room ────────────────────────────────────────────────────

function frame(width, height, room, person, personBox) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  const mask = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const inside = personBox && x >= personBox[0] && x < personBox[2] && y >= personBox[1] && y < personBox[3];
      const c = inside ? person : room;
      rgba.set([c, c, c, 255], i * 4);
      mask[i] = inside ? 1 : 0;
    }
  }
  return { rgba, mask };
}

test('BackgroundModel: the person never leaks into the room, even when one outline is backwards', () => {
  const width = 40;
  const height = 30;
  const model = new BackgroundModel(width, height, { confirm: 3 });
  const box = [10, 5, 30, 30];
  const normal = frame(width, height, 200, 40, box);
  for (let i = 0; i < 5; i++) model.observe(normal.rgba, normal.mask);
  // One bad frame: the outline says the person is room and the room is person.
  const inverted = Uint8Array.from(normal.mask, (m) => 1 - m);
  model.observe(normal.rgba, inverted);
  for (let i = 0; i < 5; i++) model.observe(normal.rgba, normal.mask);
  const { rgba, keep } = model.snapshot();
  const inside = (15 * width + 20) * 4;
  assert.equal(keep[15 * width + 20], 0, 'behind the person is still unknown (left for the AI)');
  assert.notEqual(rgba[inside], 40, 'the person was not painted into the room');
  assert.equal(rgba[(2 * width + 2) * 4], 200, 'the room is known');
  assert.ok(Math.abs(model.seenFraction - (1 - (20 * 25) / (40 * 30))) < 1e-9);
});

test('BackgroundModel: a pixel joins the room only after several room frames in a row', () => {
  const width = 8;
  const height = 8;
  const model = new BackgroundModel(width, height, { confirm: 3 });
  const empty = frame(width, height, 120, 0, null);
  model.observe(empty.rgba, empty.mask);
  model.observe(empty.rgba, empty.mask);
  assert.equal(model.seenFraction, 0);
  model.observe(empty.rgba, empty.mask);
  assert.equal(model.seenFraction, 1);
});

test('BackgroundModel: when the person moves, the room they uncovered is learned', () => {
  const width = 40;
  const height = 30;
  const model = new BackgroundModel(width, height, { confirm: 2, maxJump: 0.5 });
  const left = frame(width, height, 180, 30, [0, 0, 20, 30]);
  const right = frame(width, height, 180, 30, [20, 0, 40, 30]);
  for (let i = 0; i < 3; i++) model.observe(left.rgba, left.mask);
  for (let i = 0; i < 3; i++) model.observe(right.rgba, right.mask);
  assert.equal(model.seenFraction, 1);
  const { rgba } = model.snapshot();
  for (let i = 0; i < width * height; i++) assert.equal(rgba[i * 4], 180);
});

test('boxBlur keeps constants and averages spikes', () => {
  const width = 9;
  const height = 7;
  const flat = new Float32Array(width * height).fill(3);
  assert.ok(boxBlur(flat, width, height, 2).every((v) => Math.abs(v - 3) < 1e-6));
  const spike = new Float32Array(width * height);
  spike[3 * width + 4] = 25;
  const blurred = boxBlur(spike, width, height, 2);
  assert.ok(Math.abs(blurred[3 * width + 4] - 1) < 1e-6);
  assert.ok(Math.abs(blurred[3 * width + 2] - 1) < 1e-6, 'spread evenly over the window');
  assert.equal(blurred[3 * width + 7], 0, 'nothing beyond the window');
});

test('composeRoom: what was seen is used as seen (the frame behind you continues); the rest is filled', () => {
  const width = 120;
  const height = 80;
  const n = width * height;
  const rgba = new Uint8ClampedArray(n * 4);
  const keep = new Uint8Array(n);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const neverSeen = x >= 40 && x < 80 && y >= 50;
      const frame = x === 30 || x === 31 || x === 70 || x === 71; // a picture frame's edges, behind where you are
      keep[i] = neverSeen ? 0 : 255;
      const v = neverSeen ? 0 : frame ? 120 : 200;
      rgba.set([v, v, v, 255], i * 4);
    }
  }
  const { rgba: plate, unseen } = composeRoom({ rgba, keep, width, height });
  const at = (x, y) => plate[(y * width + x) * 4];
  assert.equal(at(70, 20), 120, 'the frame edge behind you, as it was seen');
  assert.equal(at(69, 20), 200);
  assert.equal(unseen[60 * width + 60], 255);
  assert.ok(Math.abs(at(60, 70) - 200) < 15, `never seen: filled from around it: ${at(60, 70)}`);
});

test('BackgroundModel: what you are covering keeps up with the camera\'s exposure', () => {
  const width = 20;
  const height = 10;
  const n = width * height;
  const model = new BackgroundModel(width, height, { confirm: 1, rate: 1, maxJump: 1 });
  const frame = (level) => {
    const rgba = new Uint8ClampedArray(n * 4);
    for (let i = 0; i < n; i++) rgba.set([level, level * 0.9, level * 0.8, 255], i * 4);
    return rgba;
  };
  const nobody = new Uint8Array(n);
  const you = new Uint8Array(n);
  for (let y = 0; y < height; y++) for (let x = 8; x < 12; x++) you[y * width + x] = 1;
  model.observe(frame(100), nobody); // the whole room, at one exposure
  model.observe(frame(100), you); // you step in
  model.observe(frame(120), you); // the camera brightens by 20%
  model.observe(frame(132), you); // and 10% more
  const { rgba } = model.snapshot();
  const behind = (5 * width + 10) * 4;
  const beside = (5 * width + 2) * 4;
  assert.ok(Math.abs(rgba[behind] - 132) <= 2, `the room behind you brightened with the camera: ${rgba[behind]}`);
  assert.ok(Math.abs(rgba[behind] - rgba[beside]) <= 2, 'and matches the room in view');
  assert.ok(Math.abs(rgba[behind + 2] - 132 * 0.8) <= 2, 'per color');
});

test('BackgroundModel.snapshot says which pixels are in view now and when each was seen', () => {
  const width = 4;
  const height = 1;
  const model = new BackgroundModel(width, height, { confirm: 1, maxJump: 1 });
  const picture = new Uint8ClampedArray(width * 4).fill(100);
  model.observe(picture, Uint8Array.from([0, 0, 1, 1]));
  model.observe(picture, Uint8Array.from([1, 0, 0, 1]));
  const { keep, now, stamp } = model.snapshot();
  assert.deepEqual(Array.from(keep), [255, 255, 255, 0]);
  assert.deepEqual(Array.from(now), [0, 255, 255, 0], 'pixel 0 is remembered, 1 and 2 in view');
  assert.deepEqual(Array.from(stamp), [1, 2, 2, 0]);
});
