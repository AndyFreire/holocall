import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BODY, distanceToOutline, EYE_SPACING_CM, eyeDepth, faceTriangles, holeTriangles, personRelief, PILLOW, rasterizeFaceMesh, SHAPE_LIMITS } from '../src/sender/faceShape.js';

const WIDTH = 120;
const HEIGHT = 90;
const DEPTH_SCALE = 1.274; // 2·tan(32.5°)
const FACE = { u: 0.5, v: 0.4, r: 0.06 };

// A synthetic face: a dome over an ellipse (nearest at the middle), leaning so the chin is nearer.
// (dome: how far the middle stands out, in picture widths)
function syntheticFace(dome = 0.02) {
  const cols = 15;
  const rows = 19;
  const cx = 0.5;
  const cy = 0.45;
  const rx = 0.16;
  const ry = 0.24;
  const mesh = new Float32Array(478 * 3);
  const index = (i, j) => j * cols + i;
  const inside = [];
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < cols; i++) {
      const x = cx - rx + (2 * rx * i) / (cols - 1);
      const y = cy - ry + (2 * ry * j) / (rows - 1);
      const e = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
      const k = index(i, j);
      mesh[k * 3] = x;
      mesh[k * 3 + 1] = y;
      mesh[k * 3 + 2] = -dome * Math.sqrt(Math.max(0, 1 - e)) - 0.04 * (y - cy); // dome + lean (lower = nearer)
      inside[k] = e <= 1.05;
    }
  }
  // The iris centers (468, 473): eye height, on the surface.
  for (const [k, x] of [
    [468, 0.45],
    [473, 0.55],
  ]) {
    const y = 0.4;
    const e = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
    mesh[k * 3] = x;
    mesh[k * 3 + 1] = y;
    mesh[k * 3 + 2] = -dome * Math.sqrt(1 - e) - 0.04 * (y - cy);
  }
  const connections = [];
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < cols - 1; i++) {
      const [a, b, c, d] = [index(i, j), index(i + 1, j), index(i, j + 1), index(i + 1, j + 1)];
      if (!(inside[a] && inside[b] && inside[c] && inside[d])) continue;
      for (const [p, q, r] of [
        [a, b, d],
        [a, d, c],
      ]) {
        connections.push({ start: p, end: q }, { start: q, end: r }, { start: r, end: p });
      }
    }
  }
  return { mesh, triangles: faceTriangles(connections) };
}

test('the face mesh triangles come straight from MediaPipe-style edge triples', () => {
  const triangles = faceTriangles([
    { start: 4, end: 7 },
    { start: 7, end: 9 },
    { start: 9, end: 4 },
  ]);
  assert.deepEqual(Array.from(triangles), [4, 7, 9]);
  const mesh = new Float32Array(478 * 3);
  mesh[468 * 3 + 2] = 0.1;
  mesh[473 * 3 + 2] = 0.3;
  assert.ok(Math.abs(eyeDepth(mesh) - 0.2) < 1e-6);
});

test('rasterizeFaceMesh draws the mesh: nearer in the middle, chin nearer than forehead', () => {
  const { mesh, triangles } = syntheticFace();
  const { v, covered, count } = rasterizeFaceMesh(mesh, triangles, WIDTH, HEIGHT, DEPTH_SCALE);
  assert.ok(count > 800, `covered ${count}`);
  const at = (u, vv) => {
    const i = Math.round(vv * HEIGHT - 0.5) * WIDTH + Math.round(u * WIDTH - 0.5);
    assert.ok(covered[i], `covered at ${u},${vv}`);
    return v[i];
  };
  assert.ok(at(0.5, 0.45) > at(0.6, 0.45), 'middle nearer than the side');
  assert.ok(at(0.5, 0.62) > at(0.5, 0.28), 'chin nearer than forehead (the lean)');
  assert.equal(covered[0], 0);
});

test('distanceToOutline: zero outside, growing inward, and the picture border is not an edge', () => {
  const width = 20;
  const height = 10;
  const inside = new Uint8Array(width * height);
  for (let y = 3; y < height; y++) for (let x = 5; x < 15; x++) inside[y * width + x] = 1; // a body cut off by the bottom
  const d = distanceToOutline(inside, width, height);
  assert.equal(d[0], 0);
  assert.equal(d[3 * width + 10], 1, 'top edge');
  assert.equal(d[9 * width + 10], 5, 'at the bottom of the picture, still measured from the sides');
  assert.ok(d[6 * width + 10] > d[3 * width + 10]);
});

test('personRelief: a rounded body, and with a face, the body well behind it', () => {
  const { mesh, triangles } = syntheticFace();
  const matte = new Float32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const u = (x + 0.5) / WIDTH;
      const v = (y + 0.5) / HEIGHT;
      if (((u - 0.5) / 0.2) ** 2 + ((v - 0.45) / 0.3) ** 2 <= 1 || (v > 0.7 && Math.abs(u - 0.5) < 0.4)) matte[y * WIDTH + x] = 1;
    }
  }
  const at = (s, u, v) => s[Math.round(v * HEIGHT - 0.5) * WIDTH + Math.round(u * WIDTH - 0.5)];
  // No face: the pillow.
  const pillow = personRelief({ matte, width: WIDTH, height: HEIGHT, face: null });
  assert.equal(pillow.faced, false);
  assert.equal(at(pillow.s, 0.02, 0.02), 0, 'not the person');
  const edge = at(pillow.s, 0.12, 0.9);
  const middle = at(pillow.s, 0.5, 0.9);
  assert.ok(edge > middle, 'rounded: the edge is farther than the middle');
  assert.ok(middle >= PILLOW.body - 0.01 && edge <= PILLOW.edge + 0.01, `${middle} … ${edge}`);

  // A face: real centimeters, the chest well behind the eyes.
  const face = { u: 0.5, v: 0.4, ipd: 0.08 };
  const sPerCm = (face.ipd * DEPTH_SCALE) / EYE_SPACING_CM;
  const withFace = personRelief({ matte, width: WIDTH, height: HEIGHT, face, mesh, triangles, depthScale: DEPTH_SCALE });
  assert.equal(withFace.faced, true);
  const chest = (at(withFace.s, 0.3, 0.95) - 1) / sPerCm;
  assert.ok(Math.abs(chest - BODY.chest) < 1.5, `chest ${chest.toFixed(1)} cm behind the eyes`);
  const shoulder = (at(withFace.s, 0.12, 0.9) - 1) / sPerCm;
  assert.ok(shoulder > chest + 3, `the shoulders' edge curves back: ${shoulder.toFixed(1)} cm`);
  assert.ok(at(withFace.s, 0.5, 0.47) < 1, 'the face stands out');
});

test('holeTriangles closes the eye and mouth openings in MediaPipe\'s mesh', async () => {
  const { FaceLandmarker } = await import('@mediapipe/tasks-vision');
  const fans = holeTriangles(
    [FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, FaceLandmarker.FACE_LANDMARKS_LIPS],
    [-1, -1, 13],
  );
  // Each eye's rim is 16 points (14 triangles); the mouth's opening is 20 (18).
  assert.equal(fans.length / 3, 14 + 14 + 18);
  const used = new Set(fans);
  for (const lipOutline of [61, 291, 0, 17]) assert.ok(!used.has(lipOutline), `the lips' outline (${lipOutline}) isn't filled over`);
  for (const opening of [13, 14, 78, 308, 263, 362, 33, 133]) assert.ok(used.has(opening), `${opening} is on a filled rim`);
  // Fans from one point, every edge on the rim: the triangles' edges include every rim edge.
  const edges = new Set();
  for (let t = 0; t < fans.length; t += 3) {
    for (const [a, b] of [
      [fans[t], fans[t + 1]],
      [fans[t + 1], fans[t + 2]],
      [fans[t + 2], fans[t]],
    ]) edges.add(`${Math.min(a, b)}-${Math.max(a, b)}`);
  }
  for (const { start, end } of FaceLandmarker.FACE_LANDMARKS_LEFT_EYE) assert.ok(edges.has(`${Math.min(start, end)}-${Math.max(start, end)}`));
});

// A head and shoulders, in proportion: the synthetic face is ~7 cm from its middle to its side
// when the eyes are 0.144 of the picture apart (so a picture width is ~44 cm here).
const SITTER = { u: 0.5, v: 0.4, ipd: 0.144 };
function headAndShoulders() {
  const matte = new Float32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const u = (x + 0.5) / WIDTH;
      const v = (y + 0.5) / HEIGHT;
      if (((u - 0.5) / 0.2) ** 2 + ((v - 0.36) / 0.34) ** 2 <= 1 || (v > 0.74 && Math.abs(u - 0.5) < 0.45)) matte[y * WIDTH + x] = 1;
    }
  }
  return matte;
}
const at = (s, u, v) => s[Math.round(v * HEIGHT - 0.5) * WIDTH + Math.round(u * WIDTH - 0.5)];

// (The sides of a head, seen from the front, are steep: that's its silhouette. A "cliff" would be a curtain far steeper.)
function steepestStep(s, matte, below = 0.55) {
  let steepest = 0;
  for (let y = 1; y < Math.round(below * HEIGHT); y++) {
    for (let x = 1; x < WIDTH; x++) {
      const i = y * WIDTH + x;
      if (matte[i] < 1 || matte[i - 1] < 1 || matte[i - WIDTH] < 1) continue;
      steepest = Math.max(steepest, Math.abs(s[i] - s[i - 1]), Math.abs(s[i] - s[i - WIDTH]));
    }
  }
  return steepest;
}

test('personRelief: the head is head-shaped — it curves back to the top and the sides, smoothly', () => {
  const matte = headAndShoulders();
  const { s } = personRelief({ matte, width: WIDTH, height: HEIGHT, face: SITTER, depthScale: DEPTH_SCALE });
  const forehead = at(s, 0.5, 0.3);
  const crown = at(s, 0.5, 0.1);
  const temple = at(s, 0.34, 0.38);
  assert.ok(crown > forehead + 0.06, `top of the head farther back: ${forehead} → ${crown}`);
  assert.ok(temple > forehead + 0.06, `the side farther back: ${forehead} → ${temple}`);
  assert.ok(forehead < at(s, 0.3, 0.95) - 0.2, `the front of the head well forward of the body: ${forehead}`);
  assert.ok(steepestStep(s, matte) < 0.1, `no cliffs: ${steepestStep(s, matte).toFixed(3)}`);
});

test('personRelief: the face mesh meets the skull without a cliff, and is kept exactly', () => {
  const { mesh, triangles } = syntheticFace(0.12);
  const matte = headAndShoulders();
  const { s, faced } = personRelief({ matte, width: WIDTH, height: HEIGHT, face: SITTER, mesh, triangles, depthScale: DEPTH_SCALE });
  assert.equal(faced, true);
  const raster = rasterizeFaceMesh(mesh, triangles, WIDTH, HEIGHT, DEPTH_SCALE);
  const nose = at(s, 0.5, 0.46);
  const i = Math.round(0.46 * HEIGHT - 0.5) * WIDTH + Math.round(0.5 * WIDTH - 0.5);
  assert.ok(Math.abs(nose - 1 / raster.v[i]) < 1e-6, 'the middle of the face is the mesh, exactly');
  assert.ok(steepestStep(s, matte) < 0.1, `steepest step inside the outline: ${steepestStep(s, matte).toFixed(3)}`);
});

test('personRelief: always within a person\'s depth range, and carried past the outline when asked', () => {
  const { mesh, triangles } = syntheticFace();
  for (let i = 0; i < 478; i++) mesh[i * 3 + 2] *= 40; // a wildly exaggerated mesh
  const matte = headAndShoulders();
  const { s } = personRelief({ matte, width: WIDTH, height: HEIGHT, face: SITTER, mesh, triangles, depthScale: DEPTH_SCALE, reach: 4 });
  for (let i = 0; i < s.length; i++) {
    if (!s[i]) continue;
    assert.ok(s[i] >= SHAPE_LIMITS.nearest - 1e-6 && s[i] <= SHAPE_LIMITS.farthest + 1e-6, `s[${i}] = ${s[i]}`);
  }
  const outside = Math.round(0.36 * HEIGHT) * WIDTH + Math.round(0.28 * WIDTH); // just past the head's side
  assert.equal(matte[outside], 0);
  assert.ok(s[outside] > 0, 'carried past the outline');
  assert.equal(at(s, 0.02, 0.02), 0, 'but not everywhere');
});

test('personRelief: the head tips with you', () => {
  const matte = new Float32Array(WIDTH * HEIGHT).fill(1);
  const tipped = new Float32Array(478 * 3);
  // Eyes on a line rising to the right of the picture by ~20°.
  const angle = (20 * Math.PI) / 180;
  const half = 0.072;
  tipped[468 * 3] = 0.5 - half * Math.cos(angle);
  tipped[468 * 3 + 1] = 0.4 + (half * Math.sin(angle) * WIDTH) / HEIGHT;
  tipped[473 * 3] = 0.5 + half * Math.cos(angle);
  tipped[473 * 3 + 1] = 0.4 - (half * Math.sin(angle) * WIDTH) / HEIGHT;
  const { s } = personRelief({ matte, width: WIDTH, height: HEIGHT, face: SITTER, mesh: tipped, triangles: new Uint16Array(0), depthScale: DEPTH_SCALE });
  const { s: upright } = personRelief({ matte, width: WIDTH, height: HEIGHT, face: SITTER, depthScale: DEPTH_SCALE });
  // Along the tipped head's own "up", it curves back the same as an upright head does.
  const r = 0.2;
  const tippedCrown = at(s, 0.5 - r * Math.sin(angle) * (HEIGHT / WIDTH), 0.4 - r * Math.cos(angle));
  const uprightCrown = at(upright, 0.5, 0.4 - r);
  assert.ok(Math.abs(tippedCrown - uprightCrown) < 0.015, `${tippedCrown} vs ${uprightCrown}`);
});

test('personRelief: under the chin, the surface turns back to a neck well behind it — the jaw is never pulled forward', () => {
  const { mesh, triangles } = syntheticFace(0.12);
  const matte = new Float32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const u = (x + 0.5) / WIDTH;
      const v = (y + 0.5) / HEIGHT;
      const head = ((u - 0.5) / 0.2) ** 2 + ((v - 0.36) / 0.34) ** 2 <= 1;
      const neck = v > 0.6 && Math.abs(u - 0.5) < 0.1;
      const shoulders = v > 0.84 && Math.abs(u - 0.5) < 0.45;
      if (head || neck || shoulders) matte[y * WIDTH + x] = 1;
    }
  }
  const sPerCm = (SITTER.ipd * DEPTH_SCALE) / EYE_SPACING_CM;
  const cm = (value) => (value - 1) / sPerCm;
  const { s } = personRelief({ matte, width: WIDTH, height: HEIGHT, face: SITTER, mesh, triangles, depthScale: DEPTH_SCALE });
  const raster = rasterizeFaceMesh(mesh, triangles, WIDTH, HEIGHT, DEPTH_SCALE);

  // The lower face, all the way to its rim (jaw, chin), is where the tracker measured it (at most a few mm nearer).
  let forward = 0;
  for (let i = Math.round(0.45 * HEIGHT) * WIDTH; i < s.length; i++) if (raster.covered[i] && s[i]) forward = Math.max(forward, cm(1 / raster.v[i]) - cm(s[i]));
  assert.ok(forward < 0.6, `the face's rim pulled forward by ${forward.toFixed(2)} cm`);

  // Below the chin's lowest point: steeply back to the neck.
  const x = Math.round(0.5 * WIDTH - 0.5);
  let chinRow = 0;
  for (let y = 0; y < HEIGHT; y++) if (raster.covered[y * WIDTH + x]) chinRow = y;
  const chin = cm(s[chinRow * WIDTH + x]);
  const cmPerPixel = EYE_SPACING_CM / SITTER.ipd / WIDTH;
  const rowsBelow = (centimeters) => (chinRow + Math.round(centimeters / cmPerPixel)) * WIDTH + x;
  const underChin = cm(s[rowsBelow(1.5)]);
  const neck = cm(s[rowsBelow(5)]);
  assert.ok(underChin > chin + 2, `1.5 cm below the chin: ${chin.toFixed(1)} → ${underChin.toFixed(1)} cm`);
  assert.ok(neck >= chin + 4 && neck >= BODY.neckFront - 0.5, `the neck: ${neck.toFixed(1)} cm (chin ${chin.toFixed(1)})`);
});

test('personRelief: beside your forehead and temples, the skull never stands out in front of your face', () => {
  const { mesh, triangles } = syntheticFace(0.12);
  const matte = headAndShoulders();
  const { s } = personRelief({ matte, width: WIDTH, height: HEIGHT, face: SITTER, mesh, triangles, depthScale: DEPTH_SCALE });
  const raster = rasterizeFaceMesh(mesh, triangles, WIDTH, HEIGHT, DEPTH_SCALE);
  for (const v of [0.3, 0.35, 0.4]) {
    const y = Math.round(v * HEIGHT - 0.5);
    let edge = -1;
    for (let x = 0; x < WIDTH; x++) {
      if (raster.covered[y * WIDTH + x]) {
        edge = x;
        break;
      }
    }
    assert.ok(edge > 3, `face found on row ${v}`);
    const rim = s[y * WIDTH + edge];
    for (let x = edge - 4; x < edge; x++) {
      if (matte[y * WIDTH + x] < 1) continue;
      assert.ok(s[y * WIDTH + x] >= rim - 1e-6, `row ${v}: ${s[y * WIDTH + x]} in front of the face's edge ${rim}`);
    }
  }
});

test('personRelief: the body is round across its whole width, not a flat board', () => {
  const matte = new Float32Array(WIDTH * HEIGHT);
  for (let y = Math.round(0.5 * HEIGHT); y < HEIGHT; y++) for (let x = 10; x < WIDTH - 10; x++) matte[y * WIDTH + x] = 1;
  const face = { u: 0.5, v: 0.2, ipd: 0.12 }; // a picture ~53 cm across: this torso is ~44 cm wide
  const { s } = personRelief({ matte, width: WIDTH, height: HEIGHT, face, depthScale: DEPTH_SCALE });
  const row = Math.round(0.9 * HEIGHT) * WIDTH;
  const middle = s[row + 60];
  const quarter = s[row + 35];
  const edge = s[row + 12];
  assert.ok(middle < quarter && quarter < edge, `${middle} < ${quarter} < ${edge}`);
  const span = ((BODY.sides - BODY.chest) * face.ipd * DEPTH_SCALE) / EYE_SPACING_CM; // the body's depth, edge to middle (relative distance)
  assert.ok(quarter - middle > 0.1 * span, `still rounding a quarter of the way in: ${(quarter - middle).toFixed(3)} of ${span.toFixed(3)}`);
});
