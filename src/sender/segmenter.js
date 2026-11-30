// Person segmentation: which pixels are the person, which are the room.
//
// Google's MediaPipe Selfie Segmenter (a ~250 KB model, made for video calls)
// finds your outline. The depth worker snaps it onto the picture's real edges
// and steadies it (refineMask in depthMath.js): that's the rotoscope.
//
// If it can't load, you're sent as flat video.

import { ImageSegmenter } from '@mediapipe/tasks-vision';
import { createTask } from './vision.js';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite';

export class PersonSegmenter {
  /** @returns {Promise<PersonSegmenter>} */
  static async create() {
    const segmenter = await createTask(ImageSegmenter, {
      baseOptions: { modelAssetPath: MODEL_URL },
      runningMode: 'VIDEO',
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    }, 'person outline');
    return new PersonSegmenter(segmenter);
  }

  constructor(segmenter) {
    this.segmenter = segmenter;
    this.lastTimestamp = 0;
  }

  /**
   * Person probability (0..1) for every pixel of `image`, at its size.
   * @param {HTMLCanvasElement|OffscreenCanvas|ImageBitmap} image
   * @returns {Float32Array|null}
   */
  segment(image) {
    const timestamp = Math.max(performance.now(), this.lastTimestamp + 1); // must always increase
    this.lastTimestamp = timestamp;
    let result;
    try {
      result = this.segmenter.segmentForVideo(image, timestamp);
      const masks = result.confidenceMasks;
      if (!masks?.length) return null;
      // One mask (person) for this model; if a model gives [background, person], take the last.
      return masks[masks.length - 1].getAsFloat32Array().slice();
    } catch (error) {
      console.warn('[holocall] segmentation failed', error);
      return null;
    } finally {
      result?.close?.();
    }
  }

  close() {
    this.segmenter?.close();
  }
}
