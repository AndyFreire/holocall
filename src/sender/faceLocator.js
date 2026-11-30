// Your face in your own camera picture: where it is, its 3D shape, and how
// it's tilted relative to the camera.
//
// Google's MediaPipe Face Landmarker (~3.7 MB, made for front cameras)
// tracks 478 points on the face with real 3D depth, and the head's pose.
// The sender uses it three ways:
//   - the eyes tell the outline which way round it is (person, not room),
//   - the 3D mesh is your face's shape (faceShape.js),
//   - the head's tilt says how far the camera looks up at you, so the other
//     side can stand you upright (a laptop camera usually sits below your eyes).
// It never moves or crops the picture.

import { FaceLandmarker } from '@mediapipe/tasks-vision';
import { createTask } from './vision.js';
import { faceTriangles, holeTriangles } from './faceShape.js';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const HOLD_MS = 400; // keep the last result briefly when a frame misses the face (a blink, a hand)
const TILT_SECONDS = 2; // how quickly the upright estimate follows (slow: a nod shouldn't swing the room)
const MAX_TILT = (30 * Math.PI) / 180;

/** The mesh's triangles, the same for every face, plus fans closing the eye and mouth openings. */
export const FACE_TRIANGLES = (() => {
  const surface = faceTriangles(FaceLandmarker.FACE_LANDMARKS_TESSELATION);
  const holes = holeTriangles(
    [FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, FaceLandmarker.FACE_LANDMARKS_LIPS],
    [-1, -1, 13], // 13: the middle of the upper lip's inner edge (the mouth opening, not the lips' outline)
  );
  const all = new Uint16Array(surface.length + holes.length);
  all.set(surface);
  all.set(holes, surface.length);
  return all;
})();

export class FaceLocator {
  static async create() {
    const landmarker = await createTask(FaceLandmarker, {
      baseOptions: { modelAssetPath: MODEL_URL },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: true,
    }, 'face tracker');
    return new FaceLocator(landmarker);
  }

  constructor(landmarker) {
    this.landmarker = landmarker;
    this.lastTimestamp = 0;
    this.last = null;
    this.lastSeen = 0;
    /** How far your head leans back relative to the camera, radians, smoothed (null until seen). Positive: top away from the camera. */
    this.tilt = null;
  }

  /**
   * @param {HTMLVideoElement} video  the playing camera
   * @returns {{u:number, v:number, ipd:number, mesh:Float32Array, triangles:Uint16Array, time:number}|null}
   *   eye midpoint (0..1, v down), eye spacing ÷ picture width, and the 3D mesh (x, y, z per point)
   */
  locate(video) {
    const now = performance.now();
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height || video.readyState < 2) return null;

    const timestamp = Math.max(now, this.lastTimestamp + 1); // must always increase
    this.lastTimestamp = timestamp;
    let result = null;
    try {
      result = this.landmarker.detectForVideo(video, timestamp);
    } catch (error) {
      console.warn('[holocall] face tracking failed', error);
    }
    const points = result?.faceLandmarks?.[0];
    if (!points?.length) return now - this.lastSeen < HOLD_MS ? this.last : null;

    const mesh = new Float32Array(points.length * 3);
    points.forEach((p, i) => {
      mesh[i * 3] = p.x;
      mesh[i * 3 + 1] = p.y;
      mesh[i * 3 + 2] = p.z;
    });
    const mid = (a, b) => ({ x: (points[a].x + points[b].x) / 2, y: (points[a].y + points[b].y) / 2, z: (points[a].z + points[b].z) / 2 });
    const [right, left] = points.length >= 478 ? [points[468], points[473]] : [mid(33, 133), mid(362, 263)];
    const found = {
      u: (right.x + left.x) / 2,
      v: (right.y + left.y) / 2,
      // In 3D (z is in picture widths too), so turning your head doesn't shrink it.
      ipd: Math.hypot((left.x - right.x) * width, (left.y - right.y) * height, (left.z - right.z) * width) / width,
      mesh,
      triangles: FACE_TRIANGLES,
      time: now, // when this camera frame was tracked (held results keep their old time)
    };

    const tilt = headTilt(result.facialTransformationMatrixes?.[0]?.data, points, width, height);
    if (tilt !== null) {
      const k = this.tilt === null ? 1 : 1 - Math.exp(-(now - this.lastSeen) / 1000 / TILT_SECONDS);
      this.tilt = this.tilt === null ? tilt : this.tilt + (tilt - this.tilt) * Math.min(1, k);
    }
    this.last = found;
    this.lastSeen = now;
    return found;
  }

  close() {
    this.landmarker?.close();
  }
}

/**
 * How far the head leans back relative to the camera (radians, positive = top
 * away from the camera), from the face's pose matrix: MediaPipe's camera looks
 * down −z with y up, so the head's up direction (the matrix's second column)
 * has a negative z when it leans back. Falls back to the forehead–chin line.
 */
function headTilt(matrix, points, width, height) {
  if (matrix?.length === 16) {
    // Column-major (translation in 12..14, zeros in 3, 7, 11) unless it's laid out by rows.
    const columnMajor = Math.abs(matrix[3]) + Math.abs(matrix[7]) + Math.abs(matrix[11]) < 1e-6;
    const up = columnMajor ? [matrix[4], matrix[5], matrix[6]] : [matrix[1], matrix[5], matrix[9]];
    if (up[1] > 0.3) return Math.max(-MAX_TILT, Math.min(MAX_TILT, Math.atan2(-up[2], up[1])));
  }
  const top = points[10];
  const chin = points[152];
  if (!top || !chin) return null;
  const dy = (chin.y - top.y) * height; // image y points down
  const dz = (top.z - chin.z) * width; // larger z = farther
  if (!(dy > 0)) return null;
  return Math.max(-MAX_TILT, Math.min(MAX_TILT, Math.atan2(dz, dy)));
}
