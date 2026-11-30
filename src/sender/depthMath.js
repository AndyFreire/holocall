// Helpers for the sending side: the person mask (your outline) and the room
// photo learned behind you. Plain arrays, no browser APIs, so they're tested
// directly (test/*.test.js).

import { boxBlur, guidedFilter } from '../shared/imageMath.js';

/** Grow a person mask outward by `radius` pixels (so hair and soft edges count as person). */
export function dilateMask(mask, width, height, radius) {
  return boxMax(mask, width, height, radius);
}

/** Shrink a person mask inward by `radius` pixels (the opposite of dilateMask). */
export function erodeMask(mask, width, height, radius) {
  const inverted = new Float32Array(mask.length);
  for (let i = 0; i < mask.length; i++) inverted[i] = 1 - mask[i];
  const grown = boxMax(inverted, width, height, radius);
  for (let i = 0; i < grown.length; i++) grown[i] = 1 - grown[i];
  return grown;
}

/**
 * Fill small holes and nicks in a person mask (a patterned shirt, glare on
 * glasses) without making the outline bigger: grow it, then shrink it back.
 */
export function closeMask(mask, width, height, radius) {
  return erodeMask(dilateMask(mask, width, height, radius), width, height, radius);
}

/**
 * Square-window maximum, separable (rows, then columns). Uses the van Herk /
 * Gil-Werman trick, so the cost doesn't grow with the radius.
 */
function boxMax(values, width, height, radius) {
  const r = Math.max(0, Math.floor(radius));
  const out = new Float32Array(values.length);
  if (r === 0) {
    out.set(values);
    return out;
  }
  const rows = new Float32Array(values.length);
  const longest = Math.max(width, height);
  const line = new Float32Array(longest);
  const result = new Float32Array(longest);
  const scratch = maxScratch(longest + 2 * r, 2 * r + 1);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) line[x] = values[y * width + x];
    slidingMax(line, width, r, result, scratch);
    rows.set(result.subarray(0, width), y * width);
  }
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) line[y] = rows[y * width + x];
    slidingMax(line, height, r, result, scratch);
    for (let y = 0; y < height; y++) out[y * width + x] = result[y];
  }
  return out;
}

function maxScratch(length, block) {
  const padded = Math.ceil(length / block) * block;
  return { block, padded: new Float32Array(padded), prefix: new Float32Array(padded), suffix: new Float32Array(padded) };
}

/** out[i] = max(line[i - r .. i + r]) (clipped at the ends), for i < n. */
function slidingMax(line, n, r, out, { block, padded, prefix, suffix }) {
  const total = n + 2 * r;
  const length = Math.ceil(total / block) * block;
  padded.fill(Number.NEGATIVE_INFINITY, 0, length);
  padded.set(line.subarray(0, n), r);
  for (let start = 0; start < length; start += block) {
    let best = Number.NEGATIVE_INFINITY;
    for (let i = start; i < start + block; i++) prefix[i] = best = Math.max(best, padded[i]);
    best = Number.NEGATIVE_INFINITY;
    for (let i = start + block - 1; i >= start; i--) suffix[i] = best = Math.max(best, padded[i]);
  }
  // In padded coordinates, the window for output i is [i, i + 2r]: exactly one block long.
  for (let i = 0; i < n; i++) out[i] = Math.max(suffix[i], prefix[i + 2 * r]);
}

/**
 * Which way round the person mask is, decided over many frames.
 *
 * The eyes must be "person". Some segmentation models report background
 * instead, so we check, but a single odd frame (glare on glasses, a blink, a
 * face found in the wrong place) must not flip the whole outline: that would
 * swap person and room for a frame. The verdict only changes after
 * `votes` frames in a row disagree with it.
 */
export class MaskPolarity {
  constructor({ votes = 8, settleAfter = 5, faceless = 30 } = {}) {
    this.votes = votes;
    this.settleAfter = settleAfter;
    this.faceless = faceless;
    this.flipped = false;
    this.streak = 0; // frames in a row that disagree with the verdict
    this.agreed = 0; // frames that agreed with the current verdict
    this.noFace = 0; // frames with no face to check against
    this.epoch = 0; // goes up each time the verdict changes
  }

  /**
   * Whether this frame's (corrected) mask can be trusted for learning the
   * room: the verdict has been confirmed a few times (or there's no face to
   * check, for a while), and nothing is currently disagreeing with it.
   */
  get trusted() {
    return this.streak === 0 && (this.agreed >= this.settleAfter || this.noFace >= this.faceless);
  }

  /**
   * @param {number|null} atEyes  the mask's average value around the eyes (as the model reports it), or null if unknown
   * @returns {boolean} whether to flip this frame's mask
   */
  update(atEyes) {
    if (atEyes === null || !Number.isFinite(atEyes)) {
      this.noFace++;
      return this.flipped;
    }
    const person = this.flipped ? 1 - atEyes : atEyes;
    if (person < 0.25) this.streak++;
    else if (person > 0.6) {
      this.streak = 0;
      this.agreed++;
    }
    if (this.streak >= this.votes) {
      this.flipped = !this.flipped;
      this.streak = 0;
      this.agreed = 0;
      this.epoch++;
    }
    return this.flipped;
  }
}

/** Average of `mask` in a small disk (radius r, as a fraction of width) around (u, v), v down. */
export function maskAround(mask, width, height, { u, v, r }) {
  const cx = u * width;
  const cy = v * height;
  const radius = Math.max(1, r * width * 0.5);
  let sum = 0;
  let count = 0;
  for (let y = Math.max(0, Math.floor(cy - radius)); y <= Math.min(height - 1, Math.ceil(cy + radius)); y++) {
    for (let x = Math.max(0, Math.floor(cx - radius)); x <= Math.min(width - 1, Math.ceil(cx + radius)); x++) {
      if ((x - cx) ** 2 + (y - cy) ** 2 > radius * radius) continue;
      sum += mask[y * width + x];
      count++;
    }
  }
  return count ? sum / count : null;
}

/**
 * The rotoscope: make the person mask follow the picture.
 *
 * The outline model works on a small (256-pixel) picture, so its edge is
 * blocky and wanders a little. A guided filter pulls it onto the real edges in
 * the picture (hair, ears, shoulders), and a gentle blend with the last frame
 * keeps it from flickering while still following real movement.
 *
 * @param {object} o
 * @param {Float32Array} o.mask       person probability 0..1, width × height
 * @param {Float32Array|null} o.luma  the picture's brightness 0..1 (null: no edge snapping)
 * @param {Float32Array|null} [o.previous]  last frame's result (null: no blending)
 * @returns {Float32Array} a new matte, 0..1
 */
export function refineMask({ mask, luma, width, height, previous = null }) {
  let out = luma ? guidedFilter(luma, mask, width, height, Math.max(2, Math.round(width * 0.01)), 0.002) : Float32Array.from(mask);
  if (previous?.length === out.length) {
    for (let i = 0; i < out.length; i++) {
      const change = Math.abs(out[i] - previous[i]);
      if (change < 0.35) out[i] = previous[i] + (out[i] - previous[i]) * 0.6; // calm small wobbles; real movement passes
    }
  }
  return out;
}

/** 0 below `low`, 1 above `high`, smooth in between. */
export function smoothstep(low, high, value) {
  const t = Math.min(1, Math.max(0, (value - low) / (high - low)));
  return t * t * (3 - 2 * t);
}

/**
 * Stand-in person mask for testing without a camera model (?fakedepth=1):
 * a head and shoulders that sway gently.
 */
/** Where the synthetic outline's eyes are (for testing without the face tracker). */
export function syntheticEyes(timeS = 0) {
  return { u: 0.5 + 0.04 * Math.sin(timeS * 0.8), v: 0.4, ipd: 0.065 };
}

export function syntheticPersonMask(width, height, timeS = 0) {
  const mask = new Float32Array(width * height);
  const sway = 0.04 * Math.sin(timeS * 0.8);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width;
      const v = (y + 0.5) / height; // down
      const head = ((u - 0.5 - sway) / 0.11) ** 2 + ((v - 0.42) / 0.2) ** 2 <= 1;
      const shoulders = v > 0.68 && ((u - 0.5 - sway * 0.5) / 0.32) ** 2 + ((v - 1.05) / 0.4) ** 2 <= 1;
      mask[y * width + x] = head || shoulders ? 1 : 0;
    }
  }
  return mask;
}

/**
 * The room behind the person, learned from many camera frames.
 *
 * Guards against the person leaking into the room picture (which shows up
 * as a ghost of them on the wall):
 *  - the caller passes a person mask with a wide margin (hair, motion),
 *  - a pixel joins the room picture only after it has been room `confirm`
 *    times in a row, so one bad outline can't paint the person in,
 *  - frames whose outline jumps wildly from the last one are skipped.
 * Pixels never confirmed as room are left for the AI to paint (keepMask).
 */
export class BackgroundModel {
  /**
   * @param {number} width
   * @param {number} height
   * @param {object} [options]
   * @param {number} [options.confirm=3]  room observations in a row before a pixel counts
   * @param {number} [options.rate=0.25]  how fast a known pixel follows changes (lighting)
   * @param {number} [options.maxJump=0.2] skip a frame if the person's share of the picture jumps by more than this
   */
  constructor(width, height, { confirm = 3, rate = 0.25, maxJump = 0.2 } = {}) {
    this.width = width;
    this.height = height;
    this.confirm = confirm;
    this.rate = rate;
    this.maxJump = maxJump;
    this.color = new Float32Array(width * height * 3);
    this.seen = new Uint8Array(width * height); // 1 once confirmed as room
    this.clear = new Uint8Array(width * height); // room observations in a row
    this.stamp = new Float32Array(width * height); // which observation last updated each pixel
    this.observations = 0;
    this.previous = new Float32Array(width * height * 3); // each pixel as last seen (raw), for exposure drift
    this.previousAt = new Float32Array(width * height); // …and when
    this.lastCoverage = -1;
    this.seenCount = 0;
  }

  /**
   * @param {Uint8ClampedArray|Uint8Array} rgba  the picture, width × height × 4
   * @param {Uint8Array} person  1 = person (with margin), 0 = room; width × height
   * @returns {boolean} whether the frame was used
   */
  observe(rgba, person) {
    let personCount = 0;
    for (let i = 0; i < person.length; i++) personCount += person[i] ? 1 : 0;
    const coverage = personCount / person.length;
    const jump = this.lastCoverage < 0 ? 0 : Math.abs(coverage - this.lastCoverage);
    this.lastCoverage = coverage;
    if (coverage > 0.9 || jump > this.maxJump) return false;

    const { color, seen, clear, stamp, confirm, rate, previous, previousAt } = this;
    const now = ++this.observations;

    // The camera's exposure and white balance drift (you move, the light changes). Measure the
    // change since the last observation on room pixels seen both times, and carry everything
    // remembered but out of view along with it, so the remembered room always matches the live one.
    const lit = [0, 0, 0];
    const was = [0, 0, 0];
    let samples = 0;
    for (let i = 0; i < person.length; i += 3) {
      if (person[i] || previousAt[i] !== now - 1) continue;
      for (let c = 0; c < 3; c++) {
        lit[c] += rgba[i * 4 + c];
        was[c] += previous[i * 3 + c];
      }
      samples++;
    }
    const gain = lit.map((value, c) => (samples > 50 && was[c] > 0 ? Math.min(1.2, Math.max(0.83, value / was[c])) : 1));
    const drifted = gain.some((g) => Math.abs(g - 1) > 0.002);
    for (let i = 0; i < person.length; i++) {
      if (person[i]) continue;
      previous[i * 3] = rgba[i * 4];
      previous[i * 3 + 1] = rgba[i * 4 + 1];
      previous[i * 3 + 2] = rgba[i * 4 + 2];
      previousAt[i] = now;
    }

    for (let i = 0; i < person.length; i++) {
      if (drifted && seen[i] && (person[i] || clear[i] + 1 < confirm)) {
        // Out of view this time: follow the camera's drift.
        color[i * 3] *= gain[0];
        color[i * 3 + 1] *= gain[1];
        color[i * 3 + 2] *= gain[2];
      }
      if (person[i]) {
        clear[i] = 0;
        continue;
      }
      if (clear[i] < 255) clear[i]++;
      if (clear[i] < confirm) continue;
      stamp[i] = now;
      const p = i * 4;
      const c = i * 3;
      if (!seen[i]) {
        seen[i] = 1;
        this.seenCount++;
        color[c] = rgba[p];
        color[c + 1] = rgba[p + 1];
        color[c + 2] = rgba[p + 2];
      } else {
        color[c] += (rgba[p] - color[c]) * rate;
        color[c + 1] += (rgba[p + 1] - color[c + 1]) * rate;
        color[c + 2] += (rgba[p + 2] - color[c + 2]) * rate;
      }
    }
    return true;
  }

  /** Share of the picture known to be room (0..1). */
  get seenFraction() {
    return this.seenCount / this.seen.length;
  }

  /**
   * The room picture so far (unknown pixels black), which pixels are known (keep: 255) or to
   * repair (0), which are in view right now (now: 255; the rest are remembered from earlier),
   * and when each was last updated (stamp: observation number).
   */
  snapshot() {
    const n = this.width * this.height;
    const rgba = new Uint8ClampedArray(n * 4);
    const keep = new Uint8Array(n);
    const now = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      rgba[i * 4] = this.color[i * 3];
      rgba[i * 4 + 1] = this.color[i * 3 + 1];
      rgba[i * 4 + 2] = this.color[i * 3 + 2];
      rgba[i * 4 + 3] = 255;
      keep[i] = this.seen[i] ? 255 : 0;
      now[i] = this.seen[i] && this.stamp[i] === this.observations ? 255 : 0;
    }
    return { rgba, keep, now, stamp: Float32Array.from(this.stamp) };
  }
}

/**
 * Fill holes in an image by smoothly spreading the colors around them:
 * normalized blurs at doubling sizes, each pixel taking the finest one that
 * has enough known pixels under it. Every step is the same everywhere in the
 * picture (no pyramid grid), so it can't show blocks or seams. The default
 * room fill, and the base under the AI texture.
 * @param {Uint8ClampedArray} rgba  width × height × 4, modified in place
 * @param {Uint8Array} keep  255 = known pixel, 0 = hole
 */
export function fillHoles(rgba, keep, width, height) {
  const n = width * height;
  const known = new Float32Array(n);
  const channels = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  const mean = [0, 0, 0];
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (!keep[i]) continue;
    known[i] = 1;
    count++;
    for (let c = 0; c < 3; c++) {
      channels[c][i] = rgba[i * 4 + c];
      mean[c] += rgba[i * 4 + c];
    }
  }
  if (count === n) return rgba;
  const out = [0, 1, 2].map((c) => new Float32Array(n).fill(count ? mean[c] / count : 0));
  const radii = [];
  for (let r = 2; r < Math.max(width, height) / 2; r *= 2) radii.push(r);
  const blur = (values, r) => boxBlur(boxBlur(values, width, height, r), width, height, r);
  // Coarse to fine: each finer blur takes over where it has enough known pixels to stand on.
  for (let j = radii.length - 1; j >= 0; j--) {
    const share = blur(known, radii[j]);
    const sums = channels.map((values) => blur(values, radii[j]));
    for (let i = 0; i < n; i++) {
      if (keep[i]) continue;
      const confidence = smoothstep(0.01, 0.25, share[i]);
      if (confidence <= 0) continue;
      for (let c = 0; c < 3; c++) out[c][i] += (sums[c][i] / share[i] - out[c][i]) * confidence;
    }
  }
  for (let i = 0; i < n; i++) {
    if (keep[i]) continue;
    rgba[i * 4] = out[0][i];
    rgba[i * 4 + 1] = out[1][i];
    rgba[i * 4 + 2] = out[2][i];
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

/**
 * The room plate from what the model knows (see BackgroundModel.snapshot): everything seen, as
 * it was seen (kept in step with the camera's exposure by the model), and what was never seen
 * filled smoothly from around it.
 * @returns {{ rgba: Uint8ClampedArray, unseen: Uint8Array }}  the plate, and which pixels were never seen (255)
 */
export function composeRoom({ rgba, keep, width, height }) {
  const n = width * height;
  const out = fillHoles(Uint8ClampedArray.from(rgba), keep, width, height);
  const unseen = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (!keep[i]) unseen[i] = 255;
  return { rgba: out, unseen };
}
