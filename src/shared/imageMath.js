// Small image helpers shared by both sides (plain arrays, no browser APIs).

/** Average over a (2r+1)² square, separable, edges clamped. */
export function boxBlur(values, width, height, radius) {
  const pass = (source, length, count, stride, step) => {
    const out = new Float32Array(source.length);
    for (let line = 0; line < count; line++) {
      const base = line * stride;
      let sum = 0;
      let taps = 0;
      for (let k = 0; k <= Math.min(radius, length - 1); k++) {
        sum += source[base + k * step];
        taps++;
      }
      for (let i = 0; i < length; i++) {
        out[base + i * step] = sum / taps;
        const enter = i + radius + 1;
        const leave = i - radius;
        if (enter < length) {
          sum += source[base + enter * step];
          taps++;
        }
        if (leave >= 0) {
          sum -= source[base + leave * step];
          taps--;
        }
      }
    }
    return out;
  };
  const rows = pass(values, width, height, width, 1);
  return pass(rows, height, width, 1, width);
}

/**
 * Guided filter (He, Sun & Tang, 2010): smooths `input` (a person mask) while
 * making its edges follow the edges of `guide` (the picture's brightness).
 * A coarse outline from a small segmentation model comes out hugging the
 * real outline of hair, ears and shoulders.
 *
 * @param {Float32Array} guide  brightness 0..1, width × height
 * @param {Float32Array} input  0..1, same size
 * @param {number} radius       window radius in pixels
 * @param {number} epsilon      how strong an edge must be to be followed (smaller = follows fainter edges)
 * @returns {Float32Array} 0..1
 */
export function guidedFilter(guide, input, width, height, radius, epsilon) {
  const n = width * height;
  const guideSquared = new Float32Array(n);
  const product = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    guideSquared[i] = guide[i] * guide[i];
    product[i] = guide[i] * input[i];
  }
  const meanGuide = boxBlur(guide, width, height, radius);
  const meanInput = boxBlur(input, width, height, radius);
  const meanSquared = boxBlur(guideSquared, width, height, radius);
  const meanProduct = boxBlur(product, width, height, radius);
  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const variance = meanSquared[i] - meanGuide[i] * meanGuide[i];
    const covariance = meanProduct[i] - meanGuide[i] * meanInput[i];
    a[i] = covariance / (variance + epsilon);
    b[i] = meanInput[i] - a[i] * meanGuide[i];
  }
  const meanA = boxBlur(a, width, height, radius);
  const meanB = boxBlur(b, width, height, radius);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.min(1, Math.max(0, meanA[i] * guide[i] + meanB[i]));
  return out;
}
