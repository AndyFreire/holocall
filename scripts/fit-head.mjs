// Lines a head model up with MediaPipe's canonical face, once, offline, and
// writes it out for the app (src/sender/headModel.js).
//
//   node scripts/fit-head.mjs [head.obj] [bust.obj]   (default: assets/MaleHead.obj, assets/MaleBust.obj)
//
// The head model can be any mesh of a whole head (and neck): Y up, face toward
// +Z, any units, any position. The bust (head, neck, shoulders and chest; same
// conventions) gives the body: only its shoulders and chest are kept, extended
// downward. It's lined up with the canonical face
// (assets/canonical_face_model.obj, from MediaPipe, Apache 2.0: the same face
// the face tracker's 478 points are numbered on) in three steps:
//   1. roughly: the eye openings (or, failing that, the bounding box) and the nose tip;
//   2. closely: ICP, matching each canonical face point to the nearest point
//      on the model's surface and solving for the best rotation, scale and
//      shift, until it settles;
//   3. written out in the canonical face's frame (cm), so every frame the app
//      only has to carry it onto your face the way it carries the canonical
//      face onto your tracked points (headFit.js).

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { applySimilarity, fitSimilarity } from '../src/sender/similarity.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const headPath = path.resolve(process.argv[2] ?? path.join(root, 'assets/MaleHead.obj'));
const bustPath = path.resolve(process.argv[3] ?? path.join(root, 'assets/MaleBust.obj'));
const canonicalPath = path.join(root, 'assets/canonical_face_model.obj');
const outPath = path.join(root, 'src/sender/headModel.js');

// The face tracker's points on the rigid upper face (forehead, temples, nose, cheekbones, eye
// corners): they don't move when you talk or smile, so they carry the head model.
const ANCHORS = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 109, 67, 103, 54, 21, 162, 127, 234, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 33, 133,
  362, 263, 116, 345, 123, 352, 50, 280, 101, 330, 36, 266, 119, 348, 47, 277,
];
const RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173];
const LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398];
// Lips move: left out of the close fit.
const LIPS = new Set([0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]);

function loadObj(file) {
  const vertices = [];
  const triangles = [];
  for (const line of fs.readFileSync(file, 'utf8').split(/\r?\n/)) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === 'v') vertices.push(+parts[1], +parts[2], +parts[3]);
    else if (parts[0] === 'f') {
      const ids = parts.slice(1).map((token) => {
        const index = parseInt(token.split('/')[0], 10);
        return index > 0 ? index - 1 : vertices.length / 3 + index;
      });
      for (let k = 1; k + 1 < ids.length; k++) triangles.push(ids[0], ids[k], ids[k + 1]);
    }
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) };
}

const point = (array, i) => [array[i * 3], array[i * 3 + 1], array[i * 3 + 2]];
const mean = (points) => points.reduce((sum, p) => sum.map((v, k) => v + p[k] / points.length), [0, 0, 0]);
const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Closed loops of edges that belong to only one triangle (the mesh's openings). */
function openings(mesh) {
  const uses = new Map();
  const key = (a, b) => (a < b ? `${a},${b}` : `${b},${a}`);
  for (let t = 0; t < mesh.triangles.length; t += 3) {
    for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
      const k = key(mesh.triangles[t + a], mesh.triangles[t + b]);
      uses.set(k, (uses.get(k) ?? 0) + 1);
    }
  }
  const next = new Map();
  for (const [k, count] of uses) {
    if (count !== 1) continue;
    const [a, b] = k.split(',').map(Number);
    if (!next.has(a)) next.set(a, []);
    if (!next.has(b)) next.set(b, []);
    next.get(a).push(b);
    next.get(b).push(a);
  }
  const seen = new Set();
  const loops = [];
  for (const start of next.keys()) {
    if (seen.has(start)) continue;
    const loop = [];
    const stack = [start];
    while (stack.length) {
      const v = stack.pop();
      if (seen.has(v)) continue;
      seen.add(v);
      loop.push(v);
      for (const w of next.get(v)) if (!seen.has(w)) stack.push(w);
    }
    loops.push(loop);
  }
  return loops;
}

const canonical = loadObj(canonicalPath).vertices;
const canonicalEyes = [mean(RIGHT_EYE.map((i) => point(canonical, i))), mean(LEFT_EYE.map((i) => point(canonical, i)))];
const canonicalNose = point(canonical, 4);
const NOSE_TO_CROWN_CM = 14; // nose tip to the top of the skull, on a typical adult head
const BODY_WIDER = 1.08;
const BODY_DEEPER = 1.25;

/** Line a mesh's face up with the canonical face: { fit, rms }. */
function lineUp(mesh, label) {
  const count = mesh.vertices.length / 3;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < count; i++) for (let k = 0; k < 3; k++) {
    lo[k] = Math.min(lo[k], mesh.vertices[i * 3 + k]);
    hi[k] = Math.max(hi[k], mesh.vertices[i * 3 + k]);
  }
  const size = hi.map((v, k) => v - lo[k]);
  const middle = (lo[0] + hi[0]) / 2;

  // 1. Roughly: the eye openings and nose tip; or, without openings, the nose tip and the top of the head.
  const eyeHoles = openings(mesh)
    .map((loop) => ({ loop, center: mean(loop.map((i) => point(mesh.vertices, i))) }))
    .filter(({ loop, center }) => loop.length < count / 20 && Math.abs(center[0] - middle) > size[0] * 0.04 && center[2] > lo[2] + size[2] * 0.6 && center[1] > lo[1] + size[1] * 0.5)
    .sort((a, b) => a.center[0] - b.center[0]);
  let fit;
  if (eyeHoles.length >= 2) {
    const eyes = [eyeHoles[0].center, eyeHoles[eyeHoles.length - 1].center];
    const eyesMid = mean(eyes);
    const eyeGap = distance(eyes[0], eyes[1]);
    let nose = null;
    for (let i = 0; i < count; i++) {
      const p = point(mesh.vertices, i);
      if (Math.abs(p[0] - eyesMid[0]) > eyeGap * 0.3 || p[1] > eyesMid[1] || p[1] < eyesMid[1] - eyeGap * 1.2) continue;
      if (!nose || p[2] > nose[2]) nose = p;
    }
    fit = fitSimilarity(Float64Array.from([...eyes[0], ...eyes[1], ...nose]), Float64Array.from([...canonicalEyes[0], ...canonicalEyes[1], ...canonicalNose]));
    console.log(`${label}: eye openings found`);
  } else {
    let nose = null;
    for (let i = 0; i < count; i++) {
      const p = point(mesh.vertices, i);
      if (Math.abs(p[0] - middle) > size[0] * 0.05 || p[1] < lo[1] + size[1] * 0.45) continue;
      if (!nose || p[2] > nose[2]) nose = p;
    }
    const scale = NOSE_TO_CROWN_CM / (hi[1] - nose[1]);
    fit = { scale, rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: canonicalNose.map((v, k) => v - scale * nose[k]) };
    console.log(`${label}: no eye openings: starting from the nose and the top of the head`);
  }

  // 2. Closely: ICP against points spread over the model's surface.
  const samples = [];
  for (let t = 0; t < mesh.triangles.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => point(mesh.vertices, mesh.triangles[t + k]));
    for (const [wa, wb] of [[1, 0], [0.5, 0.5], [1 / 3, 1 / 3], [0.5, 0], [0, 0.5], [2 / 3, 1 / 6], [1 / 6, 2 / 3], [1 / 6, 1 / 6]]) {
      const wc = 1 - wa - wb;
      samples.push(wa * a[0] + wb * b[0] + wc * c[0], wa * a[1] + wb * b[1] + wc * c[1], wa * a[2] + wb * b[2] + wc * c[2]);
    }
  }
  const surface = Float64Array.from(samples);
  const targets = [];
  for (let i = 0; i < canonical.length / 3; i++) if (!LIPS.has(i)) targets.push(i);
  let rms = 0;
  for (let iteration = 0; iteration < 80; iteration++) {
    const placed = applySimilarity(fit, surface, new Float64Array(surface.length));
    const matches = targets.map((i) => {
      const c = point(canonical, i);
      let best = Infinity;
      let at = 0;
      for (let j = 0; j < placed.length; j += 3) {
        const d = (placed[j] - c[0]) ** 2 + (placed[j + 1] - c[1]) ** 2 + (placed[j + 2] - c[2]) ** 2;
        if (d < best) {
          best = d;
          at = j;
        }
      }
      return { i, at, d: best };
    });
    matches.sort((a, b) => a.d - b.d);
    const kept = matches.slice(0, Math.round(matches.length * 0.85)); // the worst 15% are where the model differs
    rms = Math.sqrt(kept.reduce((sum, m) => sum + m.d, 0) / kept.length);
    const from = new Float64Array(kept.length * 3);
    const to = new Float64Array(kept.length * 3);
    kept.forEach((m, k) => {
      from.set(surface.subarray(m.at, m.at + 3), k * 3);
      to.set(point(canonical, m.i), k * 3);
    });
    const next = fitSimilarity(from, to);
    const change = Math.abs(next.scale / fit.scale - 1) + Math.hypot(...next.translation.map((v, k) => v - fit.translation[k])) * 0.01;
    fit = next;
    if (change < 1e-7) break;
  }
  console.log(`${label}: ${rms.toFixed(2)} cm RMS over the face; ${fit.scale.toFixed(4)} cm per model unit`);
  return { fit, rms };
}

/** Smooth vertex normals (area-weighted), pointing out of the mesh. */
function vertexNormals(vertices, triangles) {
  const normals = new Float64Array(vertices.length);
  for (let t = 0; t < triangles.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => triangles[t + k]);
    const [pa, pb, pc] = [a, b, c].map((i) => point(vertices, i));
    const u = pb.map((v, k) => v - pa[k]);
    const w = pc.map((v, k) => v - pa[k]);
    const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    for (const i of [a, b, c]) for (let k = 0; k < 3; k++) normals[i * 3 + k] += n[k];
  }
  // Outward: on average, normals point away from the middle of the mesh.
  const center = [0, 1, 2].map((k) => {
    let sum = 0;
    for (let i = k; i < vertices.length; i += 3) sum += vertices[i];
    return sum / (vertices.length / 3);
  });
  let agree = 0;
  for (let i = 0; i < vertices.length; i += 3) {
    for (let k = 0; k < 3; k++) agree += normals[i + k] * (vertices[i + k] - center[k]);
  }
  const sign = agree < 0 ? -1 : 1;
  for (let i = 0; i < normals.length; i += 3) {
    const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    for (let k = 0; k < 3; k++) normals[i + k] = (sign * normals[i + k]) / length;
  }
  return normals;
}

const smooth01 = (t) => {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
};

// ── The head ──────────────────────────────────────────────────────────────
const head = loadObj(headPath);
console.log(`head: ${head.vertices.length / 3} points, ${head.triangles.length / 3} triangles`);
const { fit: headFit, rms } = lineUp(head, 'head');
const placed = applySimilarity(headFit, head.vertices, new Float64Array(head.vertices.length));
let height = [Infinity, -Infinity];
for (let i = 1; i < placed.length; i += 3) height = [Math.min(height[0], placed[i]), Math.max(height[1], placed[i])];
console.log(`head: ${(height[1] - height[0]).toFixed(1)} cm tall (with neck)`);
const normals = vertexNormals(placed, head.triangles);
// Where hair grows: the scalp, above a line from the hairline over the forehead, past the tops of
// the ears, down to the nape. (Canonical frame: y up, z toward the camera.) 0..1 per point.
const hair = new Float64Array(placed.length / 3);
for (let i = 0; i < hair.length; i++) {
  const [x, y, z] = point(placed, i);
  const line = 7.5 + 0.72 * (z - 4); // the hairline: 7.5 cm above the eyes at the forehead, low at the nape
  let weight = smooth01((y - line + 1.2) / 2.4);
  // The ears themselves stick out of the hair.
  weight *= 1 - smooth01((Math.abs(x) - 6.6) / 1) * smooth01((4 - y) / 2) * smooth01((y + 4) / 2);
  hair[i] = weight;
}

// ── The body (shoulders and chest), from the bust ─────────────────────────
// Lined up by its face like the head, then only what's below the neck is kept (the head model
// has its own neck), and it's extended downward, so it reaches the bottom of a webcam's picture.
let body = null;
if (fs.existsSync(bustPath)) {
  const bust = loadObj(bustPath);
  console.log(`bust: ${bust.vertices.length / 3} points, ${bust.triangles.length / 3} triangles`);
  const { fit: bustFit } = lineUp(bust, 'bust');
  const all = applySimilarity(bustFit, bust.vertices, new Float64Array(bust.vertices.length));
  const NECK_CUT = -15; // cm below the eyes: keep the shoulders and chest
  const keep = [];
  for (let t = 0; t < bust.triangles.length; t += 3) {
    const ids = [0, 1, 2].map((k) => bust.triangles[t + k]);
    if (ids.every((i) => all[i * 3 + 1] < NECK_CUT)) keep.push(...ids);
  }
  // Renumber the kept points.
  const index = new Map();
  const vertices = [];
  const triangles = keep.map((i) => {
    if (!index.has(i)) {
      index.set(i, vertices.length / 3);
      vertices.push(all[i * 3], all[i * 3 + 1], all[i * 3 + 2]);
    }
    return index.get(i);
  });
  // Extend: the lowest opening (where the bust was cut off) drawn down, a little narrower as it goes.
  const cut = { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) };
  const loops = openings(cut).map((loop) => ({ loop, y: Math.min(...loop.map((i) => vertices[i * 3 + 1])) }));
  loops.sort((a, b) => a.y - b.y);
  const bottom = loops[0]?.loop ?? [];
  // Walk the loop in order (openings() gives its points unordered).
  const ordered = [];
  if (bottom.length) {
    const ring = new Set(bottom);
    const next = new Map();
    for (let t = 0; t < triangles.length; t += 3) {
      for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
        const [p, q] = [triangles[t + a], triangles[t + b]];
        if (ring.has(p) && ring.has(q)) {
          if (!next.has(p)) next.set(p, new Set());
          if (!next.has(q)) next.set(q, new Set());
          next.get(p).add(q);
          next.get(q).add(p);
        }
      }
    }
    let previous = -1;
    let current = bottom[0];
    for (let guard = 0; guard < bottom.length; guard++) {
      ordered.push(current);
      const step = [...(next.get(current) ?? [])].find((v) => v !== previous && !ordered.includes(v));
      if (step === undefined) break;
      previous = current;
      current = step;
    }
  }
  const EXTEND_CM = 35;
  const STEPS = 5;
  if (ordered.length > 2) {
    const center = mean(ordered.map((i) => [vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2]]));
    let ring = ordered;
    for (let step = 1; step <= STEPS; step++) {
      const drop = (EXTEND_CM * step) / STEPS;
      const narrow = 1 - 0.06 * (step / STEPS);
      const nextRing = ring.map((i, k) => {
        const source = ordered[k];
        vertices.push(center[0] + (vertices[source * 3] - center[0]) * narrow, vertices[source * 3 + 1] - drop, center[2] + (vertices[source * 3 + 2] - center[2]) * narrow);
        return vertices.length / 3 - 1;
      });
      for (let k = 0; k < ring.length; k++) {
        const k2 = (k + 1) % ring.length;
        triangles.push(ring[k], ring[k2], nextRing[k], ring[k2], nextRing[k2], nextRing[k]);
      }
      ring = nextRing;
    }
    console.log(`body: shoulders and chest below the neck, extended ${EXTEND_CM} cm down`);
  }
  // A base mesh's bust is slim: give it an adult's chest. Wider, and deeper from the front back
  // (the front stays where it is), so the chest rounds away to the sides like a real one.
  let front = -Infinity;
  for (let i = 2; i < vertices.length; i += 3) front = Math.max(front, vertices[i]);
  for (let i = 0; i < vertices.length; i += 3) {
    vertices[i] *= BODY_WIDER;
    vertices[i + 2] = front + (vertices[i + 2] - front) * BODY_DEEPER;
  }
  body = { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) };
}

// ── Written out ───────────────────────────────────────────────────────────
const round = (v) => Math.round(v * 100) / 100;
const lines = (values, perLine) => {
  const out = [];
  for (let i = 0; i < values.length; i += perLine) out.push('  ' + values.slice(i, i + perLine).join(', ') + ',');
  return out.join('\n');
};
const anchorPoints = ANCHORS.flatMap((i) => point(canonical, i).map(round));
const eyesMiddle = mean(canonicalEyes).map(round);
// Who made the meshes Holocall ships with (CC BY 4.0 asks for credit, a link, and what was changed).
const CREDITS = {
  'MaleHead.obj': 'Head: "Male Head" by Alexander Antipov, https://sketchfab.com/3d-models/male-head-0247a25a04ba46b99629130277fe39b7',
  'MaleBust.obj': 'Body: "Male Base Head" by ZEBandit3D, https://sketchfab.com/3d-models/male-base-head-f7106b2aa16d493188cd73ae797aad52',
};
const credited = [headPath, ...(body ? [bustPath] : [])].map((file) => CREDITS[path.basename(file)]).filter(Boolean);
const creditLines = credited.length
  ? `
${credited.map((line) => `// ${line}`).join('\n')}
// Both CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), and so is the geometry below, adapted from them:
// lined up with the face tracker, the scalp marked for hair, the body cut below the neck, broadened and extended.
//`
  : '';
const file = `// Generated by scripts/fit-head.mjs from ${path.relative(root, headPath)}${body ? ` and ${path.relative(root, bustPath)}` : ''}, lined up with
// MediaPipe's canonical face (assets/canonical_face_model.obj, Apache 2.0). Don't edit by hand: run
//   node scripts/fit-head.mjs
// Head fit: ${rms.toFixed(2)} cm RMS over the face.
//${creditLines}
// Frame: the canonical face's, in cm: x toward your left (the picture's right), y up, z toward the camera.

/** The head model: points (x, y, z each), triangles, outward normals, and where hair grows (0..1 per point). */
export const HEAD_MODEL = {
  vertices: new Float32Array([
${lines(Array.from(placed, round), 12)}
  ]),
  triangles: new Uint16Array([
${lines(Array.from(head.triangles), 18)}
  ]),
  normals: new Float32Array([
${lines(Array.from(normals, (v) => Math.round(v * 1000) / 1000), 12)}
  ]),
  hair: new Float32Array([
${lines(Array.from(hair, (v) => Math.round(v * 100) / 100), 24)}
  ]),
};

/** The body model (shoulders and chest, below the neck), or null: points and triangles. */
export const BODY_MODEL = ${body ? `{
  vertices: new Float32Array([
${lines(Array.from(body.vertices, round), 12)}
  ]),
  triangles: new Uint16Array([
${lines(Array.from(body.triangles), 18)}
  ]),
}` : 'null'};

/** The face tracker's points on the rigid upper face, and where they are on the canonical face (x, y, z each). */
export const FACE_ANCHORS = {
  landmarks: Uint16Array.from([${ANCHORS.join(', ')}]),
  canonical: new Float32Array([
${lines(anchorPoints, 12)}
  ]),
};

/** The middle of the canonical face's eyes. */
export const EYES_MIDDLE = [${eyesMiddle.join(', ')}];
`;
fs.writeFileSync(outPath, file);
console.log(`wrote ${path.relative(root, outPath)} (${(file.length / 1024).toFixed(0)} KB)`);
