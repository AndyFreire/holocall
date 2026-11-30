// Your 3D shape, for the rotoscoped video to sit on.
//
// No per-pixel depth guessing: a smooth surface that can't tear. When your
// face is tracked, everything is built in real centimeters behind your eyes,
// scaled by the spacing of your eyes:
//   - Your face: the face tracker's 478-point 3D mesh (MediaPipe Face
//     Landmarker), exactly as measured, with its eye and mouth openings filled.
//   - Your head: a sculpted head-and-neck model (headModel.js), placed on
//     your face every frame by the face tracker's rigid upper-face points
//     (headFit.js), so your skull, ears and neck follow your head's real pose
//     and size. Its scalp is puffed out by your hair's thickness, measured
//     from how far your outline reaches past the bare skull; past that (a big
//     hairstyle) it carries on back from the edge. Without a tracked face
//     mesh, a head-sized ellipsoid stands in.
//   - Your shoulders and chest: a sculpted torso hanging from your head,
//     turning only slowly and partly with it (headFit.js); past its outline
//     (broader shoulders, your arms) carrying on back from its edge.
//   - Under your chin: the surface turns steeply back from your jaw to your
//     neck, a column a few centimeters behind your chin.
//   - Your body: behind your face (your chest ~9 cm, your outline's edges
//     ~16 cm), rounded from your outline.
// Where these meet, the nearest one is you, joined smoothly (no creases).
// Without a face, a gently rounded "pillow" grown from your outline.
// Distances are relative to your eyes (1 = your eyes, larger = farther).

import { boxBlur } from '../shared/imageMath.js';
import { fitHead, placeBody, placeHead } from './headFit.js';

/**
 * The pillow's shape: relative distance at the outline and well inside it,
 * and how wide the rounding is, in eye spacings. (At a typical 55 cm from the
 * camera: the outline ~9 cm behind your eyes, the middle of you ~3 cm.)
 */
export const PILLOW = { edge: 1.16, body: 1.06, ramp: 1.6 };

/**
 * A typical adult head, in cm, relative to the point between the eyes: its
 * center sits a little above and well behind them. Scaled to you by the
 * spacing of your eyes (EYE_SPACING_CM), so it's in proportion to your face.
 */
export const HEAD = {
  above: 1.5,
  behind: 9.5,
  halfWidth: 7.8,
  halfHeight: 11.5,
  halfDepth: 10,
  /** Past the skull's outline (hair, ears): cm farther back per cm out… */
  hairSlope: 1,
  /** …down to about your jaw (cm from your eyes); below it, turning steeply back over `hairFade` cm. */
  hairTo: -7,
  hairFade: 4,
  /** The face mesh is matched to the skull over this much inside its rim (eye spacings)… */
  blend: 0.2,
  /**
   * Above and beside your face (forehead, temples), the skull and hair never stand out in front
   * of your face's edge: they ease back from it at least this many cm per cm.
   */
  rimSlope: 0.4,
  /** …reaching the skull over this far from your face's edge (cm). */
  rimEase: 3,
  /** The most the skull moves to meet your forehead (cm). */
  maxShift: 3,
  /** How softly the parts merge (cm). */
  union: 2,
};

/** Your neck and body, in cm behind your eyes (and below them, for heights). */
export const BODY = {
  chest: 9,
  sides: 16,
  /** How far in from your outline the body keeps rounding (cm): a torso is round across its whole width. */
  round: 18,
  neckFront: 6.5,
  neckHalfWidth: 5.5,
  neckHalfDepth: 6,
  neckFrom: -4, // the neck starts this far below your eyes (above, it's behind your face)…
  chin: -9, // …its front is `neckFront` down to about your chin…
  shoulders: -22, // …then slopes back to meet your chest here
  /** Away from your face's edge (under your chin, past your jaw) the surface turns back this steeply: cm back per cm. */
  underChin: 2.5,
  /** Past the torso model's outline (broader shoulders, arms), the surface turns back this steeply: cm back per cm. */
  pastSlope: 1,
  /** From a tracked hand, your arm eases back to your body over this far (cm). */
  arm: 20,
};

export const EYE_SPACING_CM = 6.3;

/** Nothing of you is drawn nearer or farther than this (relative distance): no spikes, whatever comes in. */
export const SHAPE_LIMITS = { nearest: 0.4, farthest: 1.6 };

/** MediaPipe's tessellation (edges listed three per triangle) → triangle vertex indices. */
export function faceTriangles(connections) {
  const triangles = new Uint16Array(Math.floor(connections.length / 3) * 3);
  for (let t = 0; t < triangles.length / 3; t++) {
    triangles[t * 3] = connections[t * 3].start;
    triangles[t * 3 + 1] = connections[t * 3 + 1].start;
    triangles[t * 3 + 2] = connections[t * 3 + 2].start;
  }
  return triangles;
}

/**
 * Triangles that close the mesh's openings (the eyes and the mouth), which
 * MediaPipe's tessellation leaves as holes: each opening's rim, as a fan.
 *
 * @param {{start:number, end:number}[][]} rims  edge lists, each one closed loop (or containing one: see `through`)
 * @param {number[]} [through]  for each rim, a vertex its loop must pass through (to pick the inner lip loop), or -1
 */
export function holeTriangles(rims, through = []) {
  const out = [];
  rims.forEach((edges, r) => {
    const next = new Map();
    for (const { start, end } of edges) {
      if (!next.has(start)) next.set(start, []);
      if (!next.has(end)) next.set(end, []);
      next.get(start).push(end);
      next.get(end).push(start);
    }
    const first = through[r] >= 0 && next.has(through[r]) ? through[r] : edges[0]?.start;
    if (first === undefined) return;
    const loop = [first];
    let previous = -1;
    let current = first;
    for (let guard = 0; guard < edges.length; guard++) {
      const step = (next.get(current) ?? []).find((vertex) => vertex !== previous);
      if (step === undefined || step === first) break;
      loop.push(step);
      previous = current;
      current = step;
    }
    for (let i = 1; i + 1 < loop.length; i++) out.push(loop[0], loop[i], loop[i + 1]);
  });
  return Uint16Array.from(out);
}

/** The z of the eyes: the iris centers if tracked (478 points), otherwise the eye corners. */
export function eyeDepth(mesh) {
  const z = (i) => mesh[i * 3 + 2];
  if (mesh.length >= 478 * 3) return (z(468) + z(473)) / 2;
  return (z(33) + z(133) + z(362) + z(263)) / 4;
}

/**
 * Draw a face mesh as relative inverse distance per pixel (1 = the eyes, larger = nearer).
 *
 * @param {Float32Array} mesh  per landmark: x, y (0..1 across the picture), z (MediaPipe: same scale as x, smaller = nearer)
 * @param {Uint16Array} triangles  three landmark indices per triangle
 * @param {number} depthScale  face-distances per unit of z: 2·tan(half the horizontal field of view)
 * @returns {{ v: Float32Array, covered: Uint8Array, count: number }}
 */
export function rasterizeFaceMesh(mesh, triangles, width, height, depthScale, eyes = eyeDepth(mesh)) {
  const n = width * height;
  const v = new Float32Array(n);
  const covered = new Uint8Array(n);
  const points = mesh.length / 3;
  const px = new Float32Array(points);
  const py = new Float32Array(points);
  const pv = new Float32Array(points);
  for (let i = 0; i < points; i++) {
    px[i] = mesh[i * 3] * width - 0.5; // pixel centers at whole numbers
    py[i] = mesh[i * 3 + 1] * height - 0.5;
    pv[i] = 1 / Math.max(0.3, 1 + depthScale * (mesh[i * 3 + 2] - eyes));
  }
  let count = 0;
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t];
    const b = triangles[t + 1];
    const c = triangles[t + 2];
    const area = (px[b] - px[a]) * (py[c] - py[a]) - (px[c] - px[a]) * (py[b] - py[a]);
    if (Math.abs(area) < 1e-9) continue;
    const x0 = Math.max(0, Math.ceil(Math.min(px[a], px[b], px[c])));
    const x1 = Math.min(width - 1, Math.floor(Math.max(px[a], px[b], px[c])));
    const y0 = Math.max(0, Math.ceil(Math.min(py[a], py[b], py[c])));
    const y1 = Math.min(height - 1, Math.floor(Math.max(py[a], py[b], py[c])));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const wa = ((px[b] - x) * (py[c] - y) - (px[c] - x) * (py[b] - y)) / area;
        const wb = ((px[c] - x) * (py[a] - y) - (px[a] - x) * (py[c] - y)) / area;
        const wc = 1 - wa - wb;
        if (wa < -1e-6 || wb < -1e-6 || wc < -1e-6) continue;
        const value = wa * pv[a] + wb * pv[b] + wc * pv[c];
        const i = y * width + x;
        if (!covered[i]) {
          covered[i] = 1;
          count++;
          v[i] = value;
        } else if (value > v[i]) {
          v[i] = value; // the nearer surface wins (a turned head covers its far cheek)
        }
      }
    }
  }
  return { v, covered, count };
}

/**
 * Distance (in pixels) from every person pixel to the nearest non-person
 * pixel (two-pass chamfer). The picture's own border isn't an edge: a body
 * cut off by the bottom of the frame carries on past it.
 *
 * @param {Uint8Array} inside  1 = person
 * @returns {Float32Array} 0 outside the person
 */
export function distanceToOutline(inside, width, height) {
  const far = 1e9;
  const d = new Float32Array(width * height);
  for (let i = 0; i < d.length; i++) d[i] = inside[i] ? far : 0;
  const D = Math.SQRT2;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!d[i]) continue;
      let best = d[i];
      if (x > 0) best = Math.min(best, d[i - 1] + 1);
      if (y > 0) {
        best = Math.min(best, d[i - width] + 1);
        if (x > 0) best = Math.min(best, d[i - width - 1] + D);
        if (x < width - 1) best = Math.min(best, d[i - width + 1] + D);
      }
      d[i] = best;
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    for (let x = width - 1; x >= 0; x--) {
      const i = y * width + x;
      if (!d[i]) continue;
      let best = d[i];
      if (x < width - 1) best = Math.min(best, d[i + 1] + 1);
      if (y < height - 1) {
        best = Math.min(best, d[i + width] + 1);
        if (x < width - 1) best = Math.min(best, d[i + width + 1] + D);
        if (x > 0) best = Math.min(best, d[i + width - 1] + D);
      }
      d[i] = best;
    }
  }
  return d;
}

/**
 * Your shape: relative distance for every pixel of the matte (0 = not you),
 * carried a little past your outline (`reach` pixels) so the soft edge always
 * has a shape under it.
 *
 * @param {object} o
 * @param {Float32Array} o.matte  0..1 (you), width × height
 * @param {{u:number, v:number, ipd:number}|null} o.face  eye midpoint (0..1, v down) and eye spacing ÷ width
 * @param {Float32Array|null} [o.mesh]  the face tracker's points (x, y, z each)
 * @param {Uint16Array|null} [o.triangles]
 * @param {number} [o.depthScale]  face-distances per unit of picture width: 2·tan(half the horizontal field of view)
 * @param {number} [o.reach]  how far past the outline to carry the shape, in pixels
 * @returns {{ s: Float32Array, faced: boolean }}
 */
export function personRelief({ matte, width, height, face = null, mesh = null, triangles = null, depthScale = 1.27, reach = 0, hands = null, hairCm = null, bodyPose = null, measureHair = true }) {
  const n = width * height;
  const inside = new Uint8Array(n);
  for (let i = 0; i < n; i++) inside[i] = matte[i] >= 0.5 ? 1 : 0;
  const known = face && face.ipd > 0;

  // The rounded body from your outline: edge → middle, smoothed (normalized over you only).
  // In cm behind your eyes when your face is known, otherwise relative distance.
  const [edge, middle] = known ? [BODY.sides, BODY.chest] : [PILLOW.edge, PILLOW.body];
  const distance = distanceToOutline(inside, width, height);
  const cmPerPixel = known ? EYE_SPACING_CM / face.ipd / width : 0;
  const ramp = known ? Math.max(3, BODY.round / cmPerPixel) : Math.max(3, PILLOW.ramp * (face?.ipd ?? 0.06) * width);
  const raw = new Float32Array(n);
  const weight = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (!inside[i]) continue;
    const t = Math.min(1, distance[i] / ramp);
    const round = Math.sqrt(1 - (1 - t) * (1 - t)); // steep at the edge, flat inside
    raw[i] = edge + (middle - edge) * round;
    weight[i] = 1;
  }
  const radius = Math.max(1, Math.round(width / 240));
  const sum = boxBlur(raw, width, height, radius);
  const count = boxBlur(weight, width, height, radius);
  const body = new Float32Array(n); // 0 = not you
  for (let i = 0; i < n; i++) {
    if (inside[i]) body[i] = sum[i] / count[i];
    else if (matte[i] >= 0.3) body[i] = count[i] > 0 ? sum[i] / count[i] : edge; // the soft edge's outer half
  }

  let s = body;
  let faced = false;
  let hair = null;
  if (known) {
    const built = anatomy({ body, width, height, face, mesh, triangles, depthScale, hairCm, bodyPose, measureHair });
    s = built.s;
    faced = built.faced;
    hair = built.hair;
    if (hands?.count) withHands(s, hands, width, height, BODY.arm / cmPerPixel);
  }
  for (let i = 0; i < n; i++) if (s[i]) s[i] = Math.min(SHAPE_LIMITS.farthest, Math.max(SHAPE_LIMITS.nearest, s[i]));
  return { s: reach > 0 ? carryOutward(s, width, height, reach) : s, faced, hair };
}

/** Smooth minimum: the nearer of two surfaces, rounded where they meet (k: how softly). */
function smoothMin(a, b, k) {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - (h * h * k) / 4;
}

/** Face, skull, hair, neck and body, in cm behind your eyes → relative distance. */
function anatomy({ body, width, height, face, mesh, triangles, depthScale, hairCm = null, bodyPose = null, measureHair = true }) {
  const n = width * height;
  // A picture-width fraction is (EYE_SPACING_CM / ipd) cm at your eyes' distance,
  // and that distance is EYE_SPACING_CM / (ipd · depthScale) cm.
  const cmPerWidth = EYE_SPACING_CM / face.ipd;
  const cmPerPixel = cmPerWidth / width;
  const sPerCm = (face.ipd * depthScale) / EYE_SPACING_CM;
  const toCm = (s) => (s - 1) / sPerCm;

  // The face mesh, with its eye and mouth openings closed.
  let raster = null;
  if (mesh && triangles) {
    raster = rasterizeFaceMesh(mesh, triangles, width, height, depthScale);
    if (raster.count < 40) raster = null;
  }
  const faceCm = raster ? new Float32Array(n) : null;
  if (raster) for (let i = 0; i < n; i++) if (raster.covered[i]) faceCm[i] = toCm(1 / raster.v[i]);
  const intoFace = raster ? distanceToOutline(raster.covered, width, height) : null;
  const nearestRim = raster ? nearestValue(raster.covered, faceCm, width, height) : null;

  // Your head's own frame: tipped with the line between your eyes.
  let roll = 0;
  if (mesh && mesh.length >= 478 * 3) {
    let dx = (mesh[473 * 3] - mesh[468 * 3]) * width;
    let dy = (mesh[468 * 3 + 1] - mesh[473 * 3 + 1]) * height; // up is positive
    if (dx < 0) [dx, dy] = [-dx, -dy];
    roll = Math.max(-0.6, Math.min(0.6, Math.atan2(dy, dx)));
  }
  const cos = Math.cos(roll);
  const sin = Math.sin(roll);
  const across = new Float32Array(n);
  const up = new Float32Array(n); // cm above your eyes
  for (let y = 0; y < height; y++) {
    const fromEyesUp = (face.v - (y + 0.5) / height) * (height / width) * cmPerWidth;
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const fromEyesAcross = ((x + 0.5) / width - face.u) * cmPerWidth;
      across[i] = fromEyesAcross * cos + fromEyesUp * sin;
      up[i] = -fromEyesAcross * sin + fromEyesUp * cos;
    }
  }
  // The head model on your face, its scalp puffed out by your hair; and your shoulders and chest.
  let model = null;
  let torso = null;
  let hair = null;
  const fit = raster && mesh.length >= 478 * 3 ? fitHead(mesh, width, height) : null;
  if (fit) {
    const eyes = eyeDepth(mesh);
    const draw = (placed) => rasterizeFaceMesh(placed.points, placed.triangles, width, height, depthScale, eyes);
    // Your hair's thickness: how far your outline reaches past the bare skull, above your eyes
    // (every so often: it hardly changes).
    const skull = measureHair || hairCm === null ? draw(placeHead(fit, width, height, 0)) : null;
    if (skull?.count >= 40) {
      const reach = distanceToOutline(invert(skull.covered), width, height);
      const past = [];
      for (let i = 0; i < n; i++) {
        if (!body[i] || skull.covered[i] || up[i] < 3) continue;
        const out = reach[i] * cmPerPixel;
        if (out < 8) past.push(out);
      }
      if (past.length > 20) {
        past.sort((a, b) => a - b);
        hair = Math.min(5, past[Math.floor(past.length * 0.9)]);
      }
    }
    const drawn = draw(placeHead(fit, width, height, hairCm ?? hair ?? 1.5));
    if (drawn.count >= 40) {
      const cm = new Float32Array(n);
      for (let i = 0; i < n; i++) if (drawn.covered[i]) cm[i] = toCm(1 / drawn.v[i]);
      // Past the model's outline: carried on from its edge (smoothed below, since a drawn outline's
      // depths are ragged and would fan out into streaks).
      const radius = Math.max(3, Math.round(width / 120));
      model = { covered: drawn.covered, cm, nearest: nearestValue(drawn.covered, cm, width, height), radius };
    }
    if (bodyPose) {
      const placed = placeBody(bodyPose.update(fit), width, height);
      const drawn = placed ? draw(placed) : null;
      if (drawn?.count >= 40) {
        const cm = new Float32Array(n);
        for (let i = 0; i < n; i++) if (drawn.covered[i]) cm[i] = toCm(1 / drawn.v[i]);
        const radius = Math.max(3, Math.round(width / 120));
        const nearest = nearestValue(drawn.covered, cm, width, height);
        // Past its outline (broader shoulders, arms): carrying on back from its edge.
        const past = new Float32Array(n);
        const marked = new Uint8Array(n);
        for (let i = 0; i < n; i++) {
          if (!body[i] || drawn.covered[i]) continue;
          const out = nearest.distance[i] * cmPerPixel;
          if (!(out < 25)) continue;
          past[i] = nearest.value[i] + BODY.pastSlope * out;
          marked[i] = 1;
        }
        torso = { covered: drawn.covered, cm, past: maskedBlur(past, marked, width, height, radius) };
      }
    }
  }

  if (model) {
    // Past the model's outline (your hair, and below your jaw toward your shoulders): continuing back
    // from its edge, gently above your jaw and steeply below it; smoothed, so it can't streak.
    const past = new Float32Array(n);
    const marked = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (!body[i] || model.covered[i]) continue;
      const out = model.nearest.distance[i] * cmPerPixel;
      if (!(out < 15)) continue;
      const fade = Math.min(1, Math.max(0, (HEAD.hairTo - up[i]) / HEAD.hairFade)); // 0 above the jaw, 1 below
      const slope = HEAD.hairSlope + fade * (BODY.underChin * 2 - HEAD.hairSlope);
      // (Hair stands only a few cm off the skull: farther out than that, it's turning around the back.)
      past[i] = model.nearest.value[i] + slope * Math.min(out, 3) + BODY.underChin * Math.max(0, out - 3);
      marked[i] = 1;
    }
    model.past = maskedBlur(past, marked, width, height, model.radius);
  }

  const skullAt = (i) => {
    const a = across[i] / HEAD.halfWidth;
    const b = (up[i] - HEAD.above) / HEAD.halfHeight;
    return a * a + b * b; // < 1: on the skull
  };

  // Move the skull forward or back to meet your forehead and temples.
  let shift = 0;
  if (raster && !model) {
    const band = Math.max(2, HEAD.blend * face.ipd * width);
    let gap = 0;
    let rim = 0;
    for (let i = 0; i < n; i++) {
      if (!raster.covered[i] || intoFace[i] > band || up[i] <= 0) continue;
      const e = skullAt(i);
      if (e >= 1) continue;
      gap += faceCm[i] - (HEAD.behind - HEAD.halfDepth * Math.sqrt(1 - e));
      rim++;
    }
    if (rim) shift = Math.max(-HEAD.maxShift, Math.min(HEAD.maxShift, gap / rim));
  }

  const k = HEAD.union;
  const s = new Float32Array(n);
  let faced = false;
  for (let i = 0; i < n; i++) {
    if (!body[i]) continue;
    let cm = body[i];
    if (torso) {
      // Your shoulders and chest: the torso model where it reaches, carrying on from it past its edge.
      if (torso.covered[i]) cm = torso.cm[i];
      else if (torso.past[i]) cm = smoothMin(cm, torso.past[i], HEAD.union);
    }

    // The head model (skull, ears, neck), with hair standing a little off it above your forehead;
    // past its outline (your hair's outline), continuing back from its edge.
    const e = model ? 0 : skullAt(i);
    if (model) {
      if (model.covered[i]) {
        cm = smoothMin(cm, model.cm[i], k);
      } else if (model.past[i]) {
        cm = smoothMin(cm, model.past[i], k);
      }
    } else if (e < 1) {
      cm = smoothMin(cm, HEAD.behind - HEAD.halfDepth * Math.sqrt(1 - e) + shift, k);
    } else {
      const fade = Math.min(1, Math.max(0, (HEAD.hairTo - up[i]) / HEAD.hairFade)); // 0 above the jaw, 1 below
      const slope = HEAD.hairSlope + fade * (BODY.underChin * 2 - HEAD.hairSlope);
      cm = smoothMin(cm, HEAD.behind + shift + slope * (Math.sqrt(e) - 1) * HEAD.halfWidth, k);
    }

    // Without the model, the neck: a column under your head, its front a few cm behind your chin
    // (and past its sides, turning back toward your shoulders).
    if (!model && up[i] < BODY.neckFrom) {
      const below = Math.max(0, BODY.chin - up[i]);
      const front = Math.min(BODY.chest, BODY.neckFront + (below * (BODY.chest - BODY.neckFront)) / (BODY.chin - BODY.shoulders));
      const a = Math.abs(across[i]) / BODY.neckHalfWidth;
      const side = a < 1 ? BODY.neckHalfDepth * (1 - Math.sqrt(1 - a * a)) : BODY.neckHalfDepth + BODY.underChin * (Math.abs(across[i]) - BODY.neckHalfWidth);
      cm = smoothMin(cm, front + side, k);
    }

    if (raster) {
      if (raster.covered[i]) {
        // Your face, exactly as measured, right to its edge (what's around it starts from there).
        faced = true;
        cm = faceCm[i];
      } else {
        const out = nearestRim.distance[i] * cmPerPixel;
        if (out < 12) {
          // Just past your face's edge, starting exactly at it.
          const rim = nearestRim.value[i];
          // Above (forehead, temples): easing over a few cm into your skull and hair, which never
          // stand out in front of your face's edge.
          const skull = Math.max(cm, rim + HEAD.rimSlope * out);
          const above = rim + (skull - rim) * smooth01(out / HEAD.rimEase);
          // Under your chin and jaw: turning steeply back to your neck.
          const neck = smoothMin(cm, rim + BODY.underChin * out, k);
          const below = rim + (neck - rim) * smooth01(out / 0.7);
          const surface = above + (below - above) * smooth01((HEAD.hairTo + 2 - up[i]) / 4);
          // Farther out, what's around your face takes over.
          cm = surface + (cm - surface) * smooth01((out - 8) / 4);
        }
      }
    }
    s[i] = 1 + cm * sPerCm;
  }
  return { s, faced, hair };
}

/**
 * Your tracked hands (rasterizeHands in handShape.js), at their own distance: on a hand, the hand;
 * near it (your wrist and forearm), easing back to your body over `armPixels`. In place.
 */
function withHands(s, hands, width, height, armPixels) {
  const n = width * height;
  const marked = new Uint8Array(n);
  for (let i = 0; i < n; i++) marked[i] = hands.cover[i] >= 0.5 && hands.s[i] > 0 ? 1 : 0;
  const nearest = nearestValue(marked, hands.s, width, height);
  for (let i = 0; i < n; i++) {
    if (!s[i]) continue;
    if (marked[i]) {
      s[i] = hands.s[i];
      continue;
    }
    const d = nearest.distance[i];
    if (!(d < armPixels)) continue;
    const eased = nearest.value[i] + (s[i] - nearest.value[i]) * smooth01(d / armPixels);
    if (eased < s[i]) s[i] = eased;
  }
}

/** Box blur over the marked pixels only (each the average of its marked neighbors), 0 elsewhere. Works only where marked. */
function maskedBlur(values, marked, width, height, radius) {
  let x0 = width;
  let x1 = -1;
  let y0 = height;
  let y1 = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!marked[y * width + x]) continue;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  const out = new Float32Array(width * height);
  if (x1 < 0) return out;
  x0 = Math.max(0, x0 - radius);
  y0 = Math.max(0, y0 - radius);
  x1 = Math.min(width - 1, x1 + radius);
  y1 = Math.min(height - 1, y1 + radius);
  const w = x1 - x0 + 1;
  const h = y1 - y0 + 1;
  const weight = new Float32Array(w * h);
  const masked = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y + y0) * width + x + x0;
      if (!marked[i]) continue;
      weight[y * w + x] = 1;
      masked[y * w + x] = values[i];
    }
  }
  const sum = boxBlur(masked, w, h, radius);
  const share = boxBlur(weight, w, h, radius);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y + y0) * width + x + x0;
      if (marked[i] && share[y * w + x] > 0) out[i] = sum[y * w + x] / share[y * w + x];
    }
  }
  return out;
}

/** For every pixel, the value at the nearest marked pixel and how far it is (pixels; chamfer). */
function nearestValue(marked, values, width, height) {
  const n = width * height;
  const distance = new Float32Array(n);
  const value = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    distance[i] = marked[i] ? 0 : 1e9;
    value[i] = marked[i] ? values[i] : 0;
  }
  const D = Math.SQRT2;
  const relax = (i, j, step) => {
    if (distance[j] + step < distance[i]) {
      distance[i] = distance[j] + step;
      value[i] = value[j];
    }
  };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!distance[i]) continue;
      if (x > 0) relax(i, i - 1, 1);
      if (y > 0) {
        relax(i, i - width, 1);
        if (x > 0) relax(i, i - width - 1, D);
        if (x < width - 1) relax(i, i - width + 1, D);
      }
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    for (let x = width - 1; x >= 0; x--) {
      const i = y * width + x;
      if (!distance[i]) continue;
      if (x < width - 1) relax(i, i + 1, 1);
      if (y < height - 1) {
        relax(i, i + width, 1);
        if (x < width - 1) relax(i, i + width + 1, D);
        if (x > 0) relax(i, i + width - 1, D);
      }
    }
  }
  return { distance, value };
}

/** 0 → 0, 1 → 1, smooth at both ends. */
function smooth01(t) {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
}

/** Carry values outward into the zeros around them, up to `steps` pixels (each takes the nearest set value). */
function carryOutward(values, width, height, steps) {
  const n = width * height;
  const set = new Uint8Array(n);
  for (let i = 0; i < n; i++) set[i] = values[i] ? 1 : 0;
  const nearest = nearestValue(set, values, width, height);
  const out = Float32Array.from(values);
  for (let i = 0; i < n; i++) if (!set[i] && nearest.distance[i] <= steps) out[i] = nearest.value[i];
  return out;
}

/** 1 where `mask` is 0 and the other way round. */
function invert(mask) {
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) out[i] = mask[i] ? 0 : 1;
  return out;
}
