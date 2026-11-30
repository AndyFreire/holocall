import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { FaceLandmarker } from '@mediapipe/tasks-vision';
import { BodyPose, fitHead, placeBody, placeHead, rotationOf, yawPitchRoll } from '../src/sender/headFit.js';
import { FACE_ANCHORS } from '../src/sender/headModel.js';
import { faceTriangles, holeTriangles, personRelief } from '../src/sender/faceShape.js';

export const WIDTH = 160;
export const HEIGHT = 120;
export const DEPTH_SCALE = 1.274;

/** A tracked face as the tracker would report it: MediaPipe's canonical face, turned `yaw` radians and placed in the picture. */
export function trackedFace({ yaw = 0, pixelsPerCm = 3, eyes = [0.5, 0.42] } = {}) {
  const canonical = fs
    .readFileSync(new URL('../assets/canonical_face_model.obj', import.meta.url), 'utf8')
    .split('\n')
    .filter((line) => line.startsWith('v '))
    .map((line) => line.split(/\s+/).slice(1, 4).map(Number));
  const ring = (ids) => ids.map((i) => canonical[i]).reduce((sum, p) => sum.map((v, k) => v + p[k] / ids.length), [0, 0, 0]);
  const right = ring([33, 133, 159, 145]);
  const left = ring([263, 362, 386, 374]);
  const points = [...canonical, ...Array(5).fill(right), ...Array(5).fill(left)]; // 468 + irises (468, 473)
  const middle = [(right[0] + left[0]) / 2, (right[1] + left[1]) / 2, (right[2] + left[2]) / 2];
  const [c, s] = [Math.cos(yaw), Math.sin(yaw)];
  const mesh = new Float32Array(478 * 3);
  points.forEach(([x, y, z], i) => {
    const [dx, dy, dz] = [x - middle[0], y - middle[1], z - middle[2]];
    const rx = c * dx + s * dz; // turned about the vertical
    const rz = -s * dx + c * dz;
    mesh[i * 3] = eyes[0] + (rx * pixelsPerCm) / WIDTH;
    mesh[i * 3 + 1] = eyes[1] - (dy * pixelsPerCm) / HEIGHT;
    mesh[i * 3 + 2] = (-rz * pixelsPerCm) / WIDTH; // larger = farther
  });
  const ipd = Math.hypot((mesh[473 * 3] - mesh[468 * 3]) * WIDTH, (mesh[473 * 3 + 1] - mesh[468 * 3 + 1]) * HEIGHT, (mesh[473 * 3 + 2] - mesh[468 * 3 + 2]) * WIDTH) / WIDTH;
  return { mesh, face: { u: eyes[0], v: eyes[1], ipd } };
}

test('placeHead: the head model lands on the tracked face, in its pose and size', () => {
  for (const yaw of [0, 0.4]) {
    const { mesh } = trackedFace({ yaw });
    const fit = fitHead(mesh, WIDTH, HEIGHT);
    assert.ok(fit);
    assert.ok(Math.abs(fit.scale - 3) < 0.01, `size: ${fit.scale} px per cm`);
    const head = placeHead(fit, WIDTH, HEIGHT);
    // Its top is above the forehead in the picture, and farther from the camera.
    let top = 0;
    for (let i = 1; i < head.points.length / 3; i++) if (head.points[i * 3 + 1] < head.points[top * 3 + 1]) top = i;
    assert.ok(head.points[top * 3 + 1] < mesh[10 * 3 + 1], 'the crown is above the forehead');
    assert.ok(head.points[top * 3 + 2] > mesh[10 * 3 + 2], 'and behind it');
  }
  assert.ok(FACE_ANCHORS.landmarks.length > 20);
});

test('personRelief with the head model: the skull rounds back from the forehead to the crown, ears and neck in place', () => {
  const { mesh, face } = trackedFace();
  const triangles = (() => {
    const surface = faceTriangles(FaceLandmarker.FACE_LANDMARKS_TESSELATION);
    const holes = holeTriangles([FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, FaceLandmarker.FACE_LANDMARKS_LIPS], [-1, -1, 13]);
    const all = new Uint16Array(surface.length + holes.length);
    all.set(surface);
    all.set(holes, surface.length);
    return all;
  })();
  // An outline: the head (a little bigger than the skull, for hair) and shoulders.
  const matte = new Float32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const u = (x + 0.5) / WIDTH;
      const v = (y + 0.5) / HEIGHT;
      if (((u - 0.5) / 0.16) ** 2 + ((v - 0.36) / 0.3) ** 2 <= 1 || (v > 0.62 && Math.abs(u - 0.5) < 0.1) || (v > 0.78 && Math.abs(u - 0.5) < 0.42)) matte[y * WIDTH + x] = 1;
    }
  }
  const { s, faced } = personRelief({ matte, width: WIDTH, height: HEIGHT, face, mesh, triangles, depthScale: DEPTH_SCALE, hairCm: 1.5 });
  assert.equal(faced, true);
  const at = (u, v) => s[Math.round(v * HEIGHT - 0.5) * WIDTH + Math.round(u * WIDTH - 0.5)];
  const cm = (value) => (value - 1) / ((face.ipd * DEPTH_SCALE) / 6.3);
  const forehead = cm(at(0.5, mesh[10 * 3 + 1] + 0.01));
  const crown = cm(at(0.5, 0.1));
  const neck = cm(at(0.5, 0.77)); // below the chin
  assert.ok(crown - forehead > 5, `the top of the head is well behind the forehead: ${forehead.toFixed(1)} → ${crown.toFixed(1)} cm`);
  assert.ok(neck > 3 && neck < 12, `the neck is a few cm behind your eyes: ${neck.toFixed(1)} cm`);
});

test('hair: measured from how far your outline reaches past the skull, and the scalp puffed out by it', () => {
  const { mesh, face } = trackedFace();
  const fit = fitHead(mesh, WIDTH, HEIGHT);
  const skull = placeHead(fit, WIDTH, HEIGHT, 0);
  // An outline: the skull's own silhouette, grown by 2 cm (6 px at 3 px per cm) for hair.
  const covered = new Uint8Array(WIDTH * HEIGHT);
  const tris = skull.triangles;
  const P = skull.points;
  for (let t = 0; t < tris.length; t += 3) {
    const [a, b, c] = [tris[t], tris[t + 1], tris[t + 2]].map((i) => [P[i * 3] * WIDTH, P[i * 3 + 1] * HEIGHT]);
    const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0])));
    const x1 = Math.min(WIDTH - 1, Math.ceil(Math.max(a[0], b[0], c[0])));
    const y0 = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1])));
    const y1 = Math.min(HEIGHT - 1, Math.ceil(Math.max(a[1], b[1], c[1])));
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(area) < 1e-9) continue;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const wa = ((b[0] - x) * (c[1] - y) - (c[0] - x) * (b[1] - y)) / area;
      const wb = ((c[0] - x) * (a[1] - y) - (a[0] - x) * (c[1] - y)) / area;
      if (wa >= 0 && wb >= 0 && 1 - wa - wb >= 0) covered[y * WIDTH + x] = 1;
    }
  }
  const matte = new Float32Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) for (let x = 0; x < WIDTH; x++) {
    let near = false;
    for (let dy = -6; dy <= 6 && !near; dy++) for (let dx = -6; dx <= 6 && !near; dx++) {
      const yy = y + dy;
      const xx = x + dx;
      if (dx * dx + dy * dy <= 36 && yy >= 0 && yy < HEIGHT && xx >= 0 && xx < WIDTH && covered[yy * WIDTH + xx]) near = true;
    }
    if (near) matte[y * WIDTH + x] = 1;
  }
  const { hair } = personRelief({ matte, width: WIDTH, height: HEIGHT, face, mesh, triangles: FACE_TRIANGLES_FOR_TEST(), depthScale: DEPTH_SCALE });
  assert.ok(hair > 1.3 && hair < 2.7, `measured ${hair} cm of hair`);
  // Puffed out: the top of the head comes nearer by about that much.
  const bare = placeHead(fit, WIDTH, HEIGHT, 0).points;
  const puffed = placeHead(fit, WIDTH, HEIGHT, 2).points;
  let top = 0;
  for (let i = 1; i < bare.length / 3; i++) if (bare[i * 3 + 1] < bare[top * 3 + 1]) top = i;
  const moved = Math.hypot((puffed[top * 3] - bare[top * 3]) * WIDTH, (puffed[top * 3 + 1] - bare[top * 3 + 1]) * HEIGHT, (puffed[top * 3 + 2] - bare[top * 3 + 2]) * WIDTH) / fit.scale;
  assert.ok(Math.abs(moved - 2) < 0.2, `the crown moved out ${moved.toFixed(2)} cm`);
});

test('body: the torso hangs from the head, and turns only partly and slowly with it', () => {
  const straight = fitHead(trackedFace().mesh, WIDTH, HEIGHT);
  const turned = fitHead(trackedFace({ yaw: 0.5 }).mesh, WIDTH, HEIGHT);
  const pose = new BodyPose({ followSeconds: 1, turnShare: 0.6 });
  pose.update(straight, 0);
  const soon = pose.update(turned, 50); // a quick glance: the body barely turns
  const yaw = (fit) => Math.atan2(fit.rotation[2], fit.rotation[8]);
  assert.ok(Math.abs(yaw(soon)) < 0.05, `a glance barely turns the body: ${yaw(soon).toFixed(3)} rad`);
  let later;
  for (let t = 100; t <= 10000; t += 100) later = pose.update(turned, t);
  assert.ok(Math.abs(Math.abs(yaw(later)) - 0.3) < 0.05, `a turn held for a while: about 60% of it (${yaw(later).toFixed(3)} rad)`);
  const body = placeBody(later, WIDTH, HEIGHT);
  assert.ok(body && body.points.length > 100);
  // Below the face, and wider than it.
  let lowest = 0;
  for (let i = 1; i < body.points.length / 3; i++) lowest = Math.max(lowest, body.points[i * 3 + 1]);
  assert.ok(lowest > 0.9, 'reaches down past the bottom of the picture');
});

function FACE_TRIANGLES_FOR_TEST() {
  const surface = faceTriangles(FaceLandmarker.FACE_LANDMARKS_TESSELATION);
  const holes = holeTriangles([FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, FaceLandmarker.FACE_LANDMARKS_LIPS], [-1, -1, 13]);
  const all = new Uint16Array(surface.length + holes.length);
  all.set(surface);
  all.set(holes, surface.length);
  return all;
}

test('body: upright the way your head usually tips (your camera looking up at you), and a nod barely tips it', () => {
  const at = (pitch) => ({ scale: 3, rotation: rotationOf(0, pitch, 0), translation: [80, 50, 0] });
  const pitchOf = (fit) => yawPitchRoll(fit.rotation)[1];
  const pose = new BodyPose();
  const first = pose.update(at(0.2), 0); // the camera looks up at you: your head and body both tip
  assert.ok(Math.abs(pitchOf(first) - 0.2) < 0.01, `shares how your head usually tips: ${pitchOf(first).toFixed(3)}`);
  let nod;
  for (let t = 33; t <= 1000; t += 33) nod = pose.update(at(0.5), t); // a second-long nod
  assert.ok(pitchOf(nod) - 0.2 < 0.06, `a nod barely tips the body: ${(pitchOf(nod) - 0.2).toFixed(3)} of 0.3 rad`);
  for (const [yaw, pitch, roll] of [[0.3, -0.2, 0.1], [-0.8, 0.4, -0.3]]) {
    const back = yawPitchRoll(rotationOf(yaw, pitch, roll));
    assert.ok(Math.abs(back[0] - yaw) + Math.abs(back[1] - pitch) + Math.abs(back[2] - roll) < 1e-9, 'yawPitchRoll undoes rotationOf');
  }
});
