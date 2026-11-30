// Your hands, drawn from the hand tracker's 21 points per hand (handLocator.js):
//   - as a solid hand shape (palm + fingers as rounded bones), added to the
//     outline so fingers are never see-through or missing;
//   - at their own distance: a hand's size in the picture says how far it is
//     (like the spacing of your eyes does for your face), and the tracker's
//     relative depth gives each finger its own.
// Plain arrays, no browser APIs, so it's tested directly.

import { EYE_SPACING_CM } from './faceShape.js';

/** A typical adult hand, in cm. Drawn at true size (a touch over): a hand drawn too thin lets the room show at its edges. */
export const HAND = {
  palmWidth: 6.8, // index knuckle to little-finger knuckle (points 5 and 17)
  palmLength: 9.3, // wrist to middle knuckle (points 0 and 9)
  slack: 1.05,
};

// Bones: [from, to, radius at `from` (cm), radius at `to` (cm)].
const BONES = [
  [0, 1, 1.6, 1.2], [1, 2, 1.2, 1.05], [2, 3, 1.0, 0.9], [3, 4, 0.9, 0.75], // thumb
  [5, 6, 0.95, 0.85], [6, 7, 0.85, 0.78], [7, 8, 0.78, 0.7], // index
  [9, 10, 0.95, 0.85], [10, 11, 0.85, 0.78], [11, 12, 0.78, 0.7], // middle
  [13, 14, 0.9, 0.8], [14, 15, 0.8, 0.74], [15, 16, 0.74, 0.66], // ring
  [17, 18, 0.82, 0.72], [18, 19, 0.72, 0.66], [19, 20, 0.66, 0.6], // little
  [0, 5, 1.6, 0.95], [0, 17, 1.6, 0.82], // the palm's sides
];
// The palm, as triangles (a fan around its middle).
const PALM = [0, 1, 5, 9, 13, 17];

/** Picture widths per cm at the hand's distance, from its palm (in 3D, so turning it doesn't shrink it). */
export function handScale(points, width, height) {
  const at = (k) => [points[k * 3] * width, points[k * 3 + 1] * height, points[k * 3 + 2] * width];
  const span = (a, b) => {
    const [p, q] = [at(a), at(b)];
    return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) / width;
  };
  return Math.max(span(5, 17) / HAND.palmWidth, span(0, 9) / HAND.palmLength);
}

/**
 * Draw the tracked hands.
 * @param {Float32Array[]} hands  21 points each (x, y 0..1, z in picture widths)
 * @param {number} width
 * @param {number} height
 * @param {object} [o]
 * @param {{ipd:number}|null} [o.face]  with the eyes known, hands get distances (relative to the eyes)
 * @param {number} [o.depthScale]  2·tan(half the horizontal field of view)
 * @param {number[]} [o.scales]  each hand's size (handScale), if already worked out (steadied over time)
 * @returns {{ cover: Float32Array, s: Float32Array, count: number }}
 *   cover: 0..1 how much of each pixel is hand; s: relative distance (1 = your eyes), 0 where unknown
 */
export function rasterizeHands(hands, width, height, { face = null, depthScale = 1.27, scales = null } = {}) {
  const n = width * height;
  const cover = new Float32Array(n);
  const s = new Float32Array(n);
  let count = 0;
  hands.forEach((points, h) => {
    const scale = scales?.[h] ?? handScale(points, width, height); // picture widths per cm
    if (!(scale > 0)) return;
    const pxPerCm = scale * width;
    // Distances relative to your eyes: the hand is (1 / (scale · depthScale)) cm away, your eyes
    // EYE_SPACING_CM / (ipd · depthScale); each point's z adds its own offset.
    const known = face && face.ipd > 0;
    const center = known ? face.ipd / (EYE_SPACING_CM * scale) : 0;
    const sPerCm = known ? (face.ipd * depthScale) / EYE_SPACING_CM : 0;
    const palmZ = PALM.reduce((sum, k) => sum + points[k * 3 + 2], 0) / PALM.length;
    const x = (k) => points[k * 3] * width;
    const y = (k) => points[k * 3 + 1] * height;
    const depth = (k) => (known ? center + ((points[k * 3 + 2] - palmZ) / scale) * sPerCm : 0);

    const mark = (i, amount, value) => {
      if (amount <= 0) return;
      if (amount > cover[i]) cover[i] = amount;
      if (value > 0 && (!s[i] || value < s[i])) s[i] = value; // the nearer surface wins
    };

    // The palm.
    const mid = [0, 0, 0];
    for (const k of PALM) {
      mid[0] += x(k) / PALM.length;
      mid[1] += y(k) / PALM.length;
      mid[2] += depth(k) / PALM.length;
    }
    for (let j = 0; j < PALM.length; j++) {
      const a = PALM[j];
      const b = PALM[(j + 1) % PALM.length];
      fillTriangle([mid[0], mid[1], mid[2]], [x(a), y(a), depth(a)], [x(b), y(b), depth(b)], width, height, (i, value) => mark(i, 1, value));
    }

    // The fingers (and the palm's rounded sides), as tapered round bones.
    for (const [a, b, ra, rb] of BONES) {
      const ax = x(a);
      const ay = y(a);
      const bx = x(b);
      const by = y(b);
      const rA = ra * pxPerCm * HAND.slack;
      const rB = rb * pxPerCm * HAND.slack;
      const reach = Math.max(rA, rB) + 1;
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - reach));
      const x1 = Math.min(width - 1, Math.ceil(Math.max(ax, bx) + reach));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by) - reach));
      const y1 = Math.min(height - 1, Math.ceil(Math.max(ay, by) + reach));
      const dx = bx - ax;
      const dy = by - ay;
      const length2 = dx * dx + dy * dy || 1;
      for (let py = y0; py <= y1; py++) {
        for (let px = x0; px <= x1; px++) {
          const cx = px + 0.5 - ax;
          const cy = py + 0.5 - ay;
          const t = Math.max(0, Math.min(1, (cx * dx + cy * dy) / length2));
          const off = Math.hypot(cx - t * dx, cy - t * dy);
          const r = rA + (rB - rA) * t;
          const amount = Math.min(1, r - off + 0.5); // one soft pixel at the edge
          if (amount <= 0) continue;
          // Round: the middle of a finger is a little nearer than its edges.
          const bulge = known ? -Math.sqrt(Math.max(0, r * r - off * off)) / pxPerCm * sPerCm * 0.5 : 0;
          mark(py * width + px, amount, known ? depth(a) + (depth(b) - depth(a)) * t + bulge : 0);
        }
      }
    }
    count++;
  });
  return { cover, s, count };
}

/** Fill a triangle (pixel centers inside it), handing each pixel and its interpolated value to `put`. */
function fillTriangle(a, b, c, width, height, put) {
  const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0])));
  const x1 = Math.min(width - 1, Math.ceil(Math.max(a[0], b[0], c[0])));
  const y0 = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1])));
  const y1 = Math.min(height - 1, Math.ceil(Math.max(a[1], b[1], c[1])));
  const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
  if (Math.abs(area) < 1e-6) return;
  for (let py = y0; py <= y1; py++) {
    for (let px = x0; px <= x1; px++) {
      const qx = px + 0.5;
      const qy = py + 0.5;
      const wa = ((b[0] - qx) * (c[1] - qy) - (c[0] - qx) * (b[1] - qy)) / area;
      const wb = ((c[0] - qx) * (a[1] - qy) - (a[0] - qx) * (c[1] - qy)) / area;
      const wc = 1 - wa - wb;
      if (wa < 0 || wb < 0 || wc < 0) continue;
      put(py * width + px, wa * a[2] + wb * b[2] + wc * c[2]);
    }
  }
}
