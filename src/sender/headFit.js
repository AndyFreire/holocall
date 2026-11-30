// The head and body models (headModel.js: a sculpted head-and-neck and a
// shoulders-and-chest, lined up once with MediaPipe's canonical face by
// scripts/fit-head.mjs), placed on you every frame.
//
//   - Head: the rotation, scale and shift that carry the canonical face's
//     rigid upper-face points (forehead, temples, nose, cheekbones, eye
//     corners) onto where the face tracker sees yours carry the whole head
//     along, so your skull, ears and neck follow your head's real pose and
//     size. Where hair grows (the scalp), the head is puffed out by your
//     hair's thickness, measured from your outline.
//   - Body: hangs from your head, but turns only slowly and partly with it
//     (you turn your head far more than your shoulders), so a nod or a glance
//     doesn't swing your chest around. It's upright whichever way your head
//     usually tips (that's mostly your camera looking up at you); nodding
//     barely tips it at all.

import { BODY_MODEL, FACE_ANCHORS, HEAD_MODEL } from './headModel.js';
import { applySimilarity, fitSimilarity } from './similarity.js';

// The canonical face's frame (x your left, y up, z toward the camera) turned into the picture's
// (x right, y down, z away from the camera): a half turn about x.
const turned = (values) => Float64Array.from(values, (value, i) => (i % 3 === 0 ? value : -value));
const MODEL = turned(HEAD_MODEL.vertices);
const NORMALS = turned(HEAD_MODEL.normals);
const ANCHORS = turned(FACE_ANCHORS.canonical);
/** The torso sits this much farther forward than the bust model has it (cm): people lean in to a screen. */
const BODY_FORWARD = 2;
const BODY = BODY_MODEL ? turned(BODY_MODEL.vertices.map((value, i) => (i % 3 === 2 ? value + BODY_FORWARD : value))) : null;
/** Roughly where your head pivots on your neck (canonical frame, cm): the body hangs from here. */
const PIVOT = turned([0, -4, -7]);

/**
 * How your head sits in the picture: the canonical face → the tracker's points.
 * @param {Float32Array} mesh  the face tracker's points (x, y 0..1 of the picture; z in picture widths)
 * @returns {{ scale:number, rotation:number[], translation:number[] } | null}  (picture pixels; z in pixels too)
 */
export function fitHead(mesh, width, height) {
  if (!mesh || mesh.length < 468 * 3) return null;
  const { landmarks } = FACE_ANCHORS;
  const seen = new Float64Array(landmarks.length * 3);
  for (let k = 0; k < landmarks.length; k++) {
    const i = landmarks[k];
    seen[k * 3] = mesh[i * 3] * width;
    seen[k * 3 + 1] = mesh[i * 3 + 1] * height;
    seen[k * 3 + 2] = mesh[i * 3 + 2] * width;
  }
  const fit = fitSimilarity(ANCHORS, seen);
  return fit.scale > 0 && Number.isFinite(fit.translation[0]) ? fit : null;
}

/**
 * The head model on your face (fitHead), its scalp puffed out by `hairCm`.
 * @returns {{ points: Float32Array, triangles: Uint16Array }}  in the tracker's terms (x, y 0..1; z picture widths)
 */
export function placeHead(fit, width, height, hairCm = 0) {
  let model = MODEL;
  if (hairCm > 0) {
    model = new Float64Array(MODEL.length);
    for (let i = 0; i < MODEL.length; i += 3) {
      const lift = hairCm * HEAD_MODEL.hair[i / 3];
      model[i] = MODEL[i] + NORMALS[i] * lift;
      model[i + 1] = MODEL[i + 1] + NORMALS[i + 1] * lift;
      model[i + 2] = MODEL[i + 2] + NORMALS[i + 2] * lift;
    }
  }
  return { points: toPicture(applySimilarity(fit, model, new Float32Array(model.length)), width, height), triangles: HEAD_MODEL.triangles };
}

/**
 * Your body's pose, following your head slowly and partly. Keep one per sender; call `update`
 * with each frame's head fit.
 */
export class BodyPose {
  constructor({ followSeconds = 1.5, turnShare = 0.6, nodShare = 0.15, tiltShare = 0.3, usualSeconds = 10 } = {}) {
    this.followSeconds = followSeconds;
    this.turnShare = turnShare; // how much of your head's (steady) turn your shoulders share
    this.nodShare = nodShare; // …of a nod (up or down, from how your head usually tips)
    this.tiltShare = tiltShare; // …of a sideways tilt
    this.usualSeconds = usualSeconds; // how your head usually tips: averaged over this long
    this.rotation = null; // quaternion [w, x, y, z]
    this.usualPitch = 0;
    this.scale = 0;
    this.time = null;
  }

  /** @returns {{ scale:number, rotation:number[], translation:number[] }} the body's fit */
  update(fit, now = performance.now()) {
    const q = quaternionOf(fit.rotation);
    const seconds = this.time === null ? Infinity : Math.max(0, now - this.time) / 1000;
    const k = 1 - Math.exp(-seconds / this.followSeconds);
    this.time = now;
    const pitch = yawPitchRoll(fit.rotation)[1];
    if (!this.rotation || Math.abs(fit.scale / this.scale - 1) > 0.5) {
      this.rotation = q;
      this.scale = fit.scale;
      this.usualPitch = pitch;
    } else {
      this.rotation = nlerp(this.rotation, q, k);
      this.scale += (fit.scale - this.scale) * k;
      this.usualPitch += (pitch - this.usualPitch) * (1 - Math.exp(-seconds / this.usualSeconds));
    }
    const [yaw, steadyPitch, roll] = yawPitchRoll(matrixOf(this.rotation));
    const rotation = rotationOf(
      yaw * this.turnShare,
      this.usualPitch + (steadyPitch - this.usualPitch) * this.nodShare,
      roll * this.tiltShare,
    );
    // Hang it from where your head pivots, as your head is placed right now.
    const pivot = applySimilarity(fit, PIVOT, [0, 0, 0]);
    const turnedPivot = applySimilarity({ scale: this.scale, rotation, translation: [0, 0, 0] }, PIVOT, [0, 0, 0]);
    return { scale: this.scale, rotation, translation: [0, 1, 2].map((k2) => pivot[k2] - turnedPivot[k2]) };
  }
}

/** The body model, placed by a BodyPose fit, or null if there's no body model. */
export function placeBody(fit, width, height) {
  if (!BODY) return null;
  return { points: toPicture(applySimilarity(fit, BODY, new Float32Array(BODY.length)), width, height), triangles: BODY_MODEL.triangles };
}

function toPicture(points, width, height) {
  for (let i = 0; i < points.length; i += 3) {
    points[i] /= width;
    points[i + 1] /= height;
    points[i + 2] /= width;
  }
  return points;
}

function quaternionOf(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const trace = a + e + i;
  let q;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    q = [0.25 * s, (h - f) / s, (c - g) / s, (d - b) / s];
  } else if (a > e && a > i) {
    const s = Math.sqrt(1 + a - e - i) * 2;
    q = [(h - f) / s, 0.25 * s, (b + d) / s, (c + g) / s];
  } else if (e > i) {
    const s = Math.sqrt(1 + e - a - i) * 2;
    q = [(c - g) / s, (b + d) / s, 0.25 * s, (f + h) / s];
  } else {
    const s = Math.sqrt(1 + i - a - e) * 2;
    q = [(d - b) / s, (c + g) / s, (f + h) / s, 0.25 * s];
  }
  return normalize(q);
}

/**
 * A rotation matrix (row-major, the picture's frame: x right, y down, z away) as turns about the
 * vertical, then across, then the line of sight: [yaw, pitch, roll] (radians). rotationOf undoes it.
 */
export function yawPitchRoll(m) {
  const pitch = Math.asin(-Math.max(-1, Math.min(1, m[5])));
  return [Math.atan2(m[2], m[8]), pitch, Math.atan2(m[3], m[4])];
}

export function rotationOf(yaw, pitch, roll) {
  const [cy, sy, cp, sp, cr, sr] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch), Math.cos(roll), Math.sin(roll)];
  // about y (yaw) · about x (pitch) · about z (roll)
  return [
    cy * cr + sy * sp * sr, sy * sp * cr - cy * sr, sy * cp,
    cp * sr, cp * cr, -sp,
    cy * sp * sr - sy * cr, sy * sr + cy * sp * cr, cy * cp,
  ];
}

function matrixOf([w, x, y, z]) {
  return [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (y * x + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (z * x - w * y), 2 * (z * y + w * x), w * w - x * x - y * y + z * z,
  ];
}

function nlerp(a, b, t) {
  const sign = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -1 : 1;
  return normalize(a.map((v, k) => v + (sign * b[k] - v) * t));
}

function normalize(q) {
  const length = Math.hypot(...q) || 1;
  return q.map((v) => v / length);
}
