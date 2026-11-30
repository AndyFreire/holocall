// Your hands in your own camera picture: 21 points per hand, with relative
// depth (Google's MediaPipe Hand Landmarker, ~7.5 MB, made for live video).
//
// The outline model is made for heads and shoulders, and only half sees a
// raised hand: fingers come out faint (the room shows through them) or go
// missing. The hand tracker fills that in: the sender draws each tracked hand
// as a solid shape into the outline, and puts it at its own distance (from its
// size), so a hand raised toward the camera stands in front of you
// (handShape.js).

import { HandLandmarker } from '@mediapipe/tasks-vision';
import { createTask } from './vision.js';

const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export class HandLocator {
  static async create() {
    const landmarker = await createTask(HandLandmarker, {
      baseOptions: { modelAssetPath: MODEL_URL },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    }, 'hand tracker');
    return new HandLocator(landmarker);
  }

  constructor(landmarker) {
    this.landmarker = landmarker;
    this.lastTimestamp = 0;
  }

  /**
   * @param {HTMLVideoElement} video  the playing camera
   * @returns {Float32Array[]}  one per hand: 21 points, x and y 0..1 of the picture (y down), z in picture widths (larger = farther)
   */
  locate(video) {
    const now = performance.now();
    if (!video.videoWidth || video.readyState < 2) return [];
    const timestamp = Math.max(now, this.lastTimestamp + 1); // must always increase
    this.lastTimestamp = timestamp;
    let result = null;
    try {
      result = this.landmarker.detectForVideo(video, timestamp);
    } catch (error) {
      console.warn('[holocall] hand tracking failed', error);
    }
    const hands = (result?.landmarks ?? [])
      .filter((points) => points?.length === 21)
      .map((points) => {
        const out = new Float32Array(21 * 3);
        points.forEach((p, i) => {
          out[i * 3] = p.x;
          out[i * 3 + 1] = p.y;
          out[i * 3 + 2] = p.z;
        });
        return out;
      });
    // No holding on to a hand a frame misses: drawn solid where it was a moment ago, it would cut
    // a hand-shaped hole into the room.
    return hands;
  }

  close() {
    this.landmarker?.close();
  }
}
