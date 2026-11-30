import { test } from 'node:test';
import assert from 'node:assert/strict';
import { handScale, rasterizeHands } from '../src/sender/handShape.js';
import { personRelief } from '../src/sender/faceShape.js';

const WIDTH = 120;
const HEIGHT = 90;
const DEPTH_SCALE = 1.274;
const FACE = { u: 0.6, v: 0.35, ipd: 0.144 };

// An open hand, palm to the camera, fingers up; `size` = palm width in picture widths.
function openHand(cx, cy, size) {
  const k = size / 0.09; // drawn at palm width 0.09, scaled
  const aspect = WIDTH / HEIGHT;
  const layout = {
    0: [0, 0.13], 1: [-0.045, 0.09], 2: [-0.07, 0.05], 3: [-0.085, 0.015], 4: [-0.095, -0.02],
    5: [-0.045, 0], 6: [-0.045, -0.06], 7: [-0.045, -0.1], 8: [-0.045, -0.13],
    9: [-0.01, -0.005], 10: [-0.01, -0.07], 11: [-0.01, -0.115], 12: [-0.01, -0.145],
    13: [0.02, 0], 14: [0.02, -0.06], 15: [0.02, -0.1], 16: [0.02, -0.13],
    17: [0.045, 0.01], 18: [0.045, -0.035], 19: [0.045, -0.065], 20: [0.045, -0.09],
  };
  const points = new Float32Array(21 * 3);
  for (let j = 0; j < 21; j++) {
    points[j * 3] = cx + layout[j][0] * k;
    points[j * 3 + 1] = cy + layout[j][1] * k * aspect; // the same shape in pixels
    points[j * 3 + 2] = 0;
  }
  return points;
}
const index = (u, v) => Math.round(v * HEIGHT - 0.5) * WIDTH + Math.round(u * WIDTH - 0.5);

test('handScale: a hand twice the size in the picture is twice as near', () => {
  const near = handScale(openHand(0.3, 0.5, 0.2), WIDTH, HEIGHT);
  const far = handScale(openHand(0.3, 0.5, 0.1), WIDTH, HEIGHT);
  assert.ok(Math.abs(near / far - 2) < 0.05, `${near} vs ${far}`);
});

test('rasterizeHands: a solid hand (palm and fingers, with gaps between them) at its own distance', () => {
  const hand = openHand(0.3, 0.55, 0.2);
  const { cover, s, count } = rasterizeHands([hand], WIDTH, HEIGHT, { face: FACE, depthScale: DEPTH_SCALE });
  assert.equal(count, 1);
  const at = (j) => index(hand[j * 3], hand[j * 3 + 1]);
  assert.equal(cover[at(9)], 1, 'the palm');
  for (const tip of [8, 12, 16, 20, 4]) assert.ok(cover[at(tip)] > 0.5, `fingertip ${tip}`);
  // Between the index and middle fingers, halfway up: room, not hand.
  const between = index((hand[6 * 3] + hand[10 * 3]) / 2, (hand[6 * 3 + 1] + hand[10 * 3 + 1]) / 2 - 0.02);
  assert.equal(cover[between], 0, 'the gap between two fingers stays open');
  // Bigger than your eyes' spacing suggests for its distance: nearer than your face.
  assert.ok(s[at(9)] > 0.4 && s[at(9)] < 1, `the hand is in front of your face: ${s[at(9)]}`);
  const smaller = rasterizeHands([openHand(0.3, 0.55, 0.1)], WIDTH, HEIGHT, { face: FACE, depthScale: DEPTH_SCALE });
  const smallHand = openHand(0.3, 0.55, 0.1);
  assert.ok(smaller.s[index(smallHand[27], smallHand[28])] > s[at(9)] * 1.8, 'half the size: twice as far');
  // Without your face, no distances, but still the shape.
  const shapeOnly = rasterizeHands([hand], WIDTH, HEIGHT);
  assert.equal(shapeOnly.cover[at(9)], 1);
  assert.equal(shapeOnly.s[at(9)], 0);
});

test('personRelief: a raised hand stands at its own distance, and the arm eases back to the body', () => {
  const hand = openHand(0.25, 0.4, 0.14);
  const hands = rasterizeHands([hand], WIDTH, HEIGHT, { face: FACE, depthScale: DEPTH_SCALE });
  const matte = new Float32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const u = (x + 0.5) / WIDTH;
      const v = (y + 0.5) / HEIGHT;
      const head = ((u - 0.6) / 0.15) ** 2 + ((v - 0.35) / 0.3) ** 2 <= 1;
      const body = v > 0.7 && Math.abs(u - 0.6) < 0.35;
      const arm = Math.abs(u - 0.25) < 0.04 && v > 0.6 && v < 0.95; // the forearm, down from the wrist
      if (head || body || arm || hands.cover[y * WIDTH + x] > 0.5) matte[y * WIDTH + x] = 1;
    }
  }
  const without = personRelief({ matte, width: WIDTH, height: HEIGHT, face: FACE, depthScale: DEPTH_SCALE });
  const { s } = personRelief({ matte, width: WIDTH, height: HEIGHT, face: FACE, depthScale: DEPTH_SCALE, hands });
  const palm = index(hand[27], hand[28]);
  assert.ok(Math.abs(s[palm] - hands.s[palm]) < 1e-6, 'the palm is where its size says');
  assert.ok(s[palm] < without.s[palm] - 0.2, `well in front of where the body would put it: ${s[palm]} vs ${without.s[palm]}`);
  const wristDown = index(0.25, hand[1] + 0.06); // a little down the forearm
  assert.ok(s[wristDown] > s[palm] && s[wristDown] < without.s[wristDown], `the forearm eases back: ${s[palm]} → ${s[wristDown]} → ${without.s[wristDown]}`);
});
