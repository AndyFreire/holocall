// Where each pixel of the other person's picture goes in 3D.
//
// Units are centimeters. Their eyes sit at the origin's depth (z = 0) and
// their room goes back toward negative z. We rebuild the scene as seen from
// their camera: a viewpoint at (0, 0, P), P being a typical face-to-webcam
// distance, with each pixel pushed back along its own camera ray. So:
//
//   - From that "home" viewpoint you see exactly the normal video: no gaps,
//     no distortion.
//   - Orbit away from it (drag) and you see the 3D shape: their face and
//     body in relief, the room behind them.
//
// How far back things go: in proportion to their relative distance (1 = their
// eyes), `relief` cm per unit, with things nearer than the eyes coming forward
// only up to `pop`.
//
// Upright: a laptop camera usually looks up at you. Their face tracker says
// by how much, and everything is turned by that angle around their eyes, so
// they stand upright and their room is a vertical wall; the home view sits
// where their real camera was.
//
// The shaders in layers.js do the same math per vertex on the GPU; this file
// is the readable reference version, used by the tests.

import { decodeDistance, DISTANCE_RANGE } from '../shared/protocol.js';

/**
 * Half-angle tangents of the sender's camera for a picture of `aspect` (w/h),
 * given the field of view across its long side.
 */
export function cameraTangents(aspect, fovDeg) {
  const long = Math.tan((fovDeg * Math.PI) / 360);
  return aspect >= 1 ? { tanX: long, tanY: long / aspect } : { tanX: long * aspect, tanY: long };
}

/** Typical distance from a face to a laptop webcam, in cm: where we rebuild their scene from. */
export const FACE_DISTANCE_CM = 55;

/**
 * The home view: their camera's viewpoint and field of view.
 * @param {number} aspect   their picture's width / height
 * @param {number} fovDeg   their camera's field of view across its long side
 * @returns {{ P:number, tanX:number, tanY:number, lifeSizeCm:number }}
 *   P: the viewpoint's distance in front of their face (cm);
 *   tanX/tanY: half-size of their picture at the face, divided by P;
 *   lifeSizeCm: depth per unit of relative distance that's true to life (= P).
 */
export function homeView(aspect, fovDeg, P = FACE_DISTANCE_CM) {
  return { P, ...cameraTangents(aspect, fovDeg), lifeSizeCm: P };
}

/**
 * Vertical field of view (degrees) for a viewer camera at the home viewpoint
 * so their whole picture shows in a canvas of `canvasAspect`, like a normal
 * video call (CSS `object-fit: contain`).
 */
export function containFovDeg(view, canvasAspect) {
  const halfHeight = Math.max(view.tanY, view.tanX / canvasAspect);
  return (2 * Math.atan(halfHeight) * 180) / Math.PI;
}

/**
 * How far a pixel is from their camera, relative to their face (1 = face,
 * 2 = twice as far), from its encoded gray level (0..1, brighter = closer).
 */
export function relativeDistance(encoded, { nearest = DISTANCE_RANGE.nearest, farthest = DISTANCE_RANGE.farthest } = {}) {
  return Math.min(farthest, Math.max(nearest, decodeDistance(encoded)));
}

/**
 * The depth curve: relative distance → z in cm (0 = the face, negative = behind it).
 *
 * @param {number} s  relative distance (1 = the face)
 * @param {object} look
 * @param {number} look.relief    cm per unit of s (lifeSizeCm × the Depth setting; 0 = flat)
 * @param {number} look.farthest  the room goes no farther than this many face-distances
 * @param {number} look.pop       farthest anything may come out in front of the face, cm
 */
export function depthZ(s, { relief, farthest, pop }) {
  const d = Math.min(s, farthest) - 1;
  return d >= 0 ? 0 - d * relief : Math.min(0 - d * relief, pop); // (0 - x: never -0)
}

/** Turn a point around the x axis (through the face) by `angle` radians: positive tips the top toward you. */
export function tiltPoint({ x, y, z }, angle) {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return { x, y: c * y - s * z, z: s * y + c * z };
}

/**
 * 3D position (cm) of the pixel at image coordinates (u, v) ∈ [0, 1]²
 * (u to the right, v UP from the bottom edge), pushed to depth z along its
 * camera ray from the home viewpoint (0, 0, P).
 *
 * @param {{ P:number, tanX:number, tanY:number }} view
 */
export function pixelPosition(u, v, z, { P, tanX, tanY }) {
  const along = (P - z) / P; // 1 at the face, 2 at P behind it
  return {
    x: (u - 0.5) * 2 * tanX * P * along,
    y: (v - 0.5) * 2 * tanY * P * along,
    z,
  };
}

/**
 * Their room: a vertical wall square to the camera, `sWall` eye-distances
 * back at their eyes' height. Returns where the pixel at (u, v) (v UP) lands
 * on it, before the upright turn (so: on its camera ray, as pixelPosition).
 * Turned upright by `tilt` (tiltPoint), every pixel's point has the same z.
 *
 * @param {{P:number, tanX:number, tanY:number}} view
 * @param {{relief:number}} look
 */
export function uprightWallPoint(u, v, view, { relief }, tilt, sWall) {
  const c = Math.cos(tilt);
  const sn = Math.sin(tilt);
  const z0 = -relief * (sWall - 1);
  const k = (v - 0.5) * 2 * view.tanY;
  const denominator = c - sn * k;
  const z = denominator > 0.05 ? (c * z0 - sn * k * view.P) / denominator : z0;
  return pixelPosition(u, v, z, view);
}
