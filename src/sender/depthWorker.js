// Turns each camera frame into the gray "shape" half of the outgoing video,
// off the main thread so the call stays smooth.
//
// Per frame:
//   1. The rotoscope: the outline model's person mask, with your tracked hands
//      drawn in solid (handShape.js: the outline model only half sees
//      fingers), snapped onto the real edges of the picture and steadied over
//      time (refineMask).
//   2. Your shape: the face tracker's 3D face mesh, in a head and on a rounded
//      body grown from that outline, with your hands at their own distance
//      (personRelief in faceShape.js). Smooth by construction, so it can't tear.
//   3. Two gray pictures (see protocol.js): the shape (inverse distance,
//      carried a little past your outline) and the outline's opacity.
//
// Messages in:  { type: 'load', fake?: boolean }
//               { type: 'faceTriangles', triangles: Uint16Array }   (once: the face mesh's triangles)
//               { type: 'frame', id, bitmap: ImageBitmap, mask?: Float32Array, face?: {u, v, ipd}, mesh?: Float32Array, hands?: Float32Array[] }
//                 (bitmap is transferred and closed here; mask is the outline model's person mask at bitmap size;
//                  face is the eye midpoint, 0..1 with v down, and eye spacing ÷ width; mesh is the face tracker's points;
//                  hands are the hand tracker's 21 points per hand)
// Messages out: { type: 'ready' }
//               { type: 'depth', id, depth: Uint8Array, alpha: Uint8Array, width, height, ms, faced, mask?: Float32Array }
//                 (mask: the refined outline, for the room plate)
//               { type: 'error', id?, message }

import { CAMERA_FOV_DEG, encodeDistance } from '../shared/protocol.js';
import { refineMask, smoothstep } from './depthMath.js';
import { personRelief } from './faceShape.js';
import { BodyPose } from './headFit.js';
import { handScale, rasterizeHands } from './handShape.js';

let fake = false;
let canvas = null;
let context = null;
let faceTriangles = null;
let previousMatte = null;
let previousShape = null;
let previousHands = []; // { x, y, scale } per hand last frame, to steady each hand's distance
let hairCm = null; // your hair's thickness, steadied over time (measured each frame from your outline)
const bodyPose = new BodyPose(); // your shoulders and chest: following your head slowly
let frameCount = 0;
const SHAPE_LONG_SIDE = 320; // your shape is worked out at this size (pixels across)

self.onmessage = ({ data }) => {
  try {
    if (data.type === 'load') {
      fake = Boolean(data.fake);
      self.postMessage({ type: 'ready' });
    } else if (data.type === 'faceTriangles') {
      faceTriangles = data.triangles;
    } else if (data.type === 'frame') {
      frame(data);
    }
  } catch (error) {
    data.bitmap?.close?.();
    self.postMessage({ type: 'error', id: data.id, message: error?.message || String(error) });
  }
};

function frame({ id, bitmap, mask, face, mesh, hands }) {
  const start = performance.now();
  const { width, height } = bitmap;

  // The picture's brightness, for snapping the outline to real edges.
  let luma = null;
  if (!fake) {
    if (!canvas || canvas.width !== width || canvas.height !== height) {
      canvas = new OffscreenCanvas(width, height);
      context = canvas.getContext('2d', { willReadFrequently: true });
    }
    context.drawImage(bitmap, 0, 0);
    const pixels = context.getImageData(0, 0, width, height).data;
    luma = new Float32Array(width * height);
    for (let i = 0, p = 0; i < luma.length; i++, p += 4) luma[i] = (0.299 * pixels[p] + 0.587 * pixels[p + 1] + 0.114 * pixels[p + 2]) / 255;
  }
  bitmap.close();

  const depth = new Uint8Array(width * height);
  const alpha = new Uint8Array(width * height);
  let faced = false;
  let matte = null;
  if (mask?.length === width * height) {
    const long = Math.tan((CAMERA_FOV_DEG * Math.PI) / 360);
    const tanX = width >= height ? long : (long * width) / height;

    // 1. The rotoscope, with your tracked hands drawn in solid: before snapping to the picture's
    //    edges (so their outline follows your real fingers), and their insides again after.
    const handMap = hands?.length ? rasterizeHands(hands, width, height, { face, depthScale: 2 * tanX, scales: steadyHandScales(hands, width, height) }) : null;
    if (!hands?.length) previousHands = [];
    if (handMap) for (let i = 0; i < mask.length; i++) if (handMap.cover[i] > mask[i]) mask[i] = handMap.cover[i];
    if (previousMatte?.length !== mask.length) previousMatte = null;
    matte = refineMask({ mask, luma, width, height, previous: previousMatte });
    if (handMap) {
      // The tracked hand, solid to its edge: the outline model's faint fingers (and the outline's
      // easing over time) never let the room show through a hand.
      for (let i = 0; i < matte.length; i++) if (handMap.cover[i] > matte[i]) matte[i] = handMap.cover[i];
    }
    previousMatte = matte;

    // 2. Your shape: worked out at a smaller size (it's smooth; the outline keeps the detail), then
    //    scaled up to the outline's.
    const scale = Math.min(1, SHAPE_LONG_SIDE / Math.max(width, height));
    const shapeWidth = Math.max(8, Math.round(width * scale));
    const shapeHeight = Math.max(8, Math.round(height * scale));
    const small = scale < 1 ? resample(matte, width, height, shapeWidth, shapeHeight) : matte;
    const relief = personRelief({
      hands: handMap && scale < 1 ? rasterizeHands(hands, shapeWidth, shapeHeight, { face, depthScale: 2 * tanX, scales: previousHands.map((hand) => hand.scale) }) : handMap,
      hairCm,
      bodyPose,
      measureHair: frameCount++ % 6 === 0,
      matte: small,
      width: shapeWidth,
      height: shapeHeight,
      face,
      mesh: faceTriangles ? mesh : null,
      triangles: faceTriangles,
      depthScale: 2 * tanX,
      reach: Math.max(3, Math.round(shapeWidth * 0.02)), // a shape under the soft edge, and a little beyond
    });
    faced = relief.faced;
    if (relief.hair !== null) hairCm = hairCm === null ? relief.hair : hairCm + (relief.hair - hairCm) * 0.05;
    const s = scale < 1 ? resampleShape(relief.s, shapeWidth, shapeHeight, width, height) : relief.s;
    // A little calm over time (the face mesh jitters by a millimeter or two).
    if (previousShape?.length === s.length) {
      for (let i = 0; i < s.length; i++) {
        const before = previousShape[i];
        if (s[i] > 0 && before > 0 && Math.abs(s[i] - before) < 0.03) s[i] = before + (s[i] - before) * 0.5;
      }
    }
    previousShape = s;

    // 3. Gray: inverse distance, and the outline's opacity, separately.
    for (let i = 0; i < depth.length; i++) {
      alpha[i] = Math.round(255 * smoothstep(0.3, 0.7, matte[i]));
      if (!(s[i] > 0)) continue;
      depth[i] = Math.round(encodeDistance(s[i]) * 255);
    }
  }

  const outline = matte ? matte.slice() : null;
  self.postMessage(
    { type: 'depth', id, depth, alpha, width, height, ms: performance.now() - start, faced, mask: outline },
    outline ? [depth.buffer, alpha.buffer, outline.buffer] : [depth.buffer, alpha.buffer],
  );
}

/**
 * Each hand's size (and so its distance), steadied over a few frames: the tracker's points jitter
 * by a pixel or two, which would make a still hand swim back and forth.
 */
function steadyHandScales(hands, width, height) {
  const next = hands.map((points) => ({ x: points[9 * 3], y: points[9 * 3 + 1], scale: handScale(points, width, height) }));
  for (const hand of next) {
    const before = previousHands.find((old) => Math.hypot(old.x - hand.x, old.y - hand.y) < 0.08);
    if (before && Math.abs(hand.scale / before.scale - 1) < 0.25) hand.scale = before.scale + (hand.scale - before.scale) * 0.35;
  }
  previousHands = next;
  return next.map((hand) => hand.scale);
}

/** Bilinear resize of a w × h picture of values to W × H. */
function resample(values, w, h, W, H) {
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const sy = Math.min(h - 1, Math.max(0, ((y + 0.5) * h) / H - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(h - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < W; x++) {
      const sx = Math.min(w - 1, Math.max(0, ((x + 0.5) * w) / W - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(w - 1, x0 + 1);
      const fx = sx - x0;
      const top = values[y0 * w + x0] * (1 - fx) + values[y0 * w + x1] * fx;
      const bottom = values[y1 * w + x0] * (1 - fx) + values[y1 * w + x1] * fx;
      out[y * W + x] = top * (1 - fy) + bottom * fy;
    }
  }
  return out;
}

/** The same for a shape (0 = no shape): only real distances are blended, so edges don't sag toward 0. */
function resampleShape(values, w, h, W, H) {
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const sy = Math.min(h - 1, Math.max(0, ((y + 0.5) * h) / H - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(h - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < W; x++) {
      const sx = Math.min(w - 1, Math.max(0, ((x + 0.5) * w) / W - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(w - 1, x0 + 1);
      const fx = sx - x0;
      let sum = 0;
      let weight = 0;
      for (const [i, k] of [
        [y0 * w + x0, (1 - fx) * (1 - fy)],
        [y0 * w + x1, fx * (1 - fy)],
        [y1 * w + x0, (1 - fx) * fy],
        [y1 * w + x1, fx * fy],
      ]) {
        if (values[i] > 0 && k > 0) {
          sum += values[i] * k;
          weight += k;
        }
      }
      if (weight > 0.25) out[y * W + x] = sum / weight;
    }
  }
  return out;
}
