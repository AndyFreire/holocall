// The best rotation, uniform scale and shift that carry one set of 3D points
// onto another (least squares): Horn's quaternion method. Used to place the
// head model on your face every frame (headFit.js), and offline to line the
// model up with MediaPipe's canonical face (scripts/fit-head.mjs).

/**
 * @param {ArrayLike<number>} from  x, y, z per point
 * @param {ArrayLike<number>} to    x, y, z per point (same count)
 * @param {ArrayLike<number>} [weights]  one per point (default 1)
 * @returns {{ scale: number, rotation: number[], translation: number[] }}
 *   rotation is 3×3, row-major: to ≈ scale · rotation · from + translation
 */
export function fitSimilarity(from, to, weights = null) {
  const count = Math.min(from.length, to.length) / 3;
  let total = 0;
  const a0 = [0, 0, 0];
  const b0 = [0, 0, 0];
  for (let i = 0; i < count; i++) {
    const w = weights ? weights[i] : 1;
    total += w;
    for (let k = 0; k < 3; k++) {
      a0[k] += w * from[i * 3 + k];
      b0[k] += w * to[i * 3 + k];
    }
  }
  for (let k = 0; k < 3; k++) {
    a0[k] /= total || 1;
    b0[k] /= total || 1;
  }
  // Cross-covariance of the centered points, and how spread out `from` is.
  const S = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  let spread = 0;
  for (let i = 0; i < count; i++) {
    const w = weights ? weights[i] : 1;
    const a = [from[i * 3] - a0[0], from[i * 3 + 1] - a0[1], from[i * 3 + 2] - a0[2]];
    const b = [to[i * 3] - b0[0], to[i * 3 + 1] - b0[1], to[i * 3 + 2] - b0[2]];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r * 3 + c] += w * a[r] * b[c];
    spread += w * (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  }
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = S;
  const N = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  const q = largestEigenvector(N);
  const [w, x, y, z] = q;
  const rotation = [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (y * x + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (z * x - w * y), 2 * (z * y + w * x), w * w - x * x - y * y + z * z,
  ];
  // Scale: how far `to` reaches along the rotated `from`.
  let reach = 0;
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) reach += rotation[r * 3 + c] * S[c * 3 + r];
  const scale = spread > 0 ? reach / spread : 1;
  const translation = [0, 1, 2].map(
    (r) => b0[r] - scale * (rotation[r * 3] * a0[0] + rotation[r * 3 + 1] * a0[1] + rotation[r * 3 + 2] * a0[2]),
  );
  return { scale, rotation, translation };
}

/** Apply a fit to points (x, y, z each), into `out` (or a new array). */
export function applySimilarity({ scale, rotation: R, translation: t }, points, out = new Float32Array(points.length)) {
  for (let i = 0; i < points.length; i += 3) {
    const x = points[i];
    const y = points[i + 1];
    const z = points[i + 2];
    out[i] = scale * (R[0] * x + R[1] * y + R[2] * z) + t[0];
    out[i + 1] = scale * (R[3] * x + R[4] * y + R[5] * z) + t[1];
    out[i + 2] = scale * (R[6] * x + R[7] * y + R[8] * z) + t[2];
  }
  return out;
}

/** The eigenvector of a symmetric 4×4 matrix with the largest eigenvalue (cyclic Jacobi). */
function largestEigenvector(matrix) {
  const a = matrix.map((row) => row.slice());
  const v = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += a[p][q] * a[p][q];
    if (off < 1e-24) break;
    for (let p = 0; p < 4; p++) {
      for (let q = p + 1; q < 4; q++) {
        if (Math.abs(a[p][q]) < 1e-30) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < 4; k++) {
          const akp = a[k][p];
          const akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < 4; k++) {
          const apk = a[p][k];
          const aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 4; k++) {
          const vkp = v[k][p];
          const vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let k = 1; k < 4; k++) if (a[k][k] > a[best][best]) best = k;
  const out = [v[0][best], v[1][best], v[2][best], v[3][best]];
  const length = Math.hypot(...out) || 1;
  return out.map((value) => value / length);
}
