// The sending side: camera → outline + face → one packed video track.
//
// For every camera frame we can keep up with:
//   1. copy the whole camera picture (no cropping or panning: the view stays
//      still, like a normal video call),
//   2. find your outline (segmenter) on a small copy, and hand that copy to
//      the depth worker with your face tracker's 3D mesh,
//   3. when your shape comes back (depthWorker.js), draw the color picture
//      with your shape and outline beside it (see protocol.js) into the
//      outgoing canvas, and push exactly one video frame.
// Because step 3 always pairs a shape with the very frame it came from, shape
// and color can't drift apart.

import { closeMask, MaskPolarity, maskAround } from './depthMath.js';

/** Outline detail presets: working size along the long side (sharper outline vs. less work). */
export const OUTLINE_DETAIL = {
  fast: 320,
  balanced: 480,
  detail: 640,
};

const MAX_PICTURE_HEIGHT = 720; // 1280×720 for an HD webcam

export class DepthSender {
  /**
   * @param {object} options
   * @param {HTMLVideoElement} options.video  the playing camera
   * @param {keyof typeof OUTLINE_DETAIL} [options.quality='balanced']
   * @param {boolean} [options.fake=false]    synthetic outline, no camera models (for testing)
   * @param {() => ({u:number, v:number, ipd:number, mesh?:Float32Array, triangles?:Uint16Array}|null)} [options.locateFace]
   *        where your eyes are in the camera picture right now (0..1, v down; ipd = eye spacing / picture width),
   *        and your face tracker's 3D mesh, which shapes your face (faceShape.js)
   * @param {() => Float32Array[]} [options.locateHands]  your hands right now (21 points each; handLocator.js):
   *        drawn solid into the outline and at their own distance (handShape.js)
   * @param {{ segment(image): Float32Array|null }} [options.segmenter]  person outline, optional
   * @param {number} [options.inFlight=2]     frames queued at the worker at once
   */
  constructor({ video, quality = 'balanced', fake = false, locateFace = () => null, locateHands = () => [], segmenter = null, inFlight = 2 }) {
    this.video = video;
    this.quality = quality;
    this.fake = fake;
    this.locateFace = locateFace;
    this.locateHands = locateHands;
    this.segmenter = segmenter;
    this.polarity = new MaskPolarity();
    this.maxInFlight = inFlight;

    this.canvas = document.createElement('canvas'); // outgoing [color | shape over outline]
    this.context = this.canvas.getContext('2d', { alpha: false });
    this.depthCanvas = document.createElement('canvas'); // your shape at working size
    this.depthContext = this.depthCanvas.getContext('2d');
    this.alphaCanvas = document.createElement('canvas'); // your outline's opacity at working size
    this.alphaContext = this.alphaCanvas.getContext('2d');
    this.small = document.createElement('canvas'); // working-size copy for the outline and the shape
    this.smallContext = this.small.getContext('2d', { alpha: false, willReadFrequently: false });
    this.slots = []; // holding canvases for frames waiting on depth
    this.pending = new Map(); // id → slot
    this.nextId = 1;
    this.running = false;
    this.track = null;

    /** Live numbers for the stats readout. */
    this.stats = { fps: 0, ms: 0, width: 0, height: 0, outline: false, faced: false, hands: 0 };
    this.frameTimes = [];

    /** (error) => void, when the shape worker keeps failing. */
    this.onError = null;
    /** (picture canvas, refined person mask, maskWidth, maskHeight, epoch) => void, for each trusted frame (the room plate learns from it). */
    this.onCapture = null;
  }

  /** Start the shape worker. */
  load() {
    this.worker = new Worker(new URL('./depthWorker.js', import.meta.url), { type: 'module' });
    return new Promise((resolve, reject) => {
      this.worker.onmessage = ({ data }) => {
        if (data.type === 'ready') {
          this.worker.onmessage = (event) => this.#onMessage(event.data);
          resolve();
        } else if (data.type === 'error') reject(new Error(data.message));
      };
      this.worker.onerror = (event) => reject(new Error(event.message || 'The 3D worker could not start.'));
      this.worker.postMessage({ type: 'load', fake: this.fake });
    });
  }

  /** The outgoing video (no audio). Valid after start(). */
  get stream() {
    return this.outStream;
  }

  start() {
    this.#resize();
    this.outStream = this.canvas.captureStream(0); // 0 = only when we call requestFrame()
    this.track = this.outStream.getVideoTracks()[0];
    // Ask the encoder to keep detail (a crisp outline) over frame rate when bandwidth is tight.
    if ('contentHint' in this.track) this.track.contentHint = 'detail';
    this.running = true;
    this.#pump();
  }

  stop() {
    this.running = false;
    this.track?.stop();
    this.worker?.terminate();
  }

  setQuality(quality) {
    if (OUTLINE_DETAIL[quality]) this.quality = quality;
  }

  /** The picture size we send (one half of the packed frame): the whole camera picture, at most 720 high. */
  #pictureSize() {
    const { videoWidth: w = 640, videoHeight: h = 480 } = this.video;
    const scale = Math.min(1, MAX_PICTURE_HEIGHT / h);
    // Width a multiple of 4 and height of 2, so the side panel's halves come out whole.
    return { width: Math.round((w * scale) / 4) * 4, height: Math.round((h * scale) / 2) * 2 };
  }

  #resize() {
    const { width, height } = this.#pictureSize();
    if (width === this.width && height === this.height) return;
    this.width = width;
    this.height = height;
    this.canvas.width = width + width / 2;
    this.canvas.height = height;
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, this.canvas.width, height);
    // (holding canvases are resized when next used, so frames in flight aren't wiped)
  }

  // Keep up to `maxInFlight` frames at the worker. Each new camera frame tops it up.
  #pump() {
    const video = this.video;
    const step = () => {
      if (!this.running) return;
      this.#capture();
      if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(step);
      else requestAnimationFrame(step);
    };
    step();
  }

  async #capture() {
    const video = this.video;
    if (this.pending.size >= this.maxInFlight || video.readyState < 2 || !video.videoWidth) return;
    this.#resize();

    let slot = this.slots.find((candidate) => !candidate.busy);
    if (!slot) {
      slot = document.createElement('canvas');
      this.slots.push(slot);
    }
    if (slot.width !== this.width || slot.height !== this.height) {
      slot.width = this.width;
      slot.height = this.height;
    }
    slot.busy = true;
    const id = this.nextId++;
    this.pending.set(id, slot);

    slot.getContext('2d', { alpha: false }).drawImage(video, 0, 0, this.width, this.height);
    // Your face: where your eyes are, and the tracker's 3D mesh.
    const face = this.locateFace();
    const eyes = face && face.u > 0.03 && face.u < 0.97 && face.v > 0.03 && face.v < 0.97 ? { u: face.u, v: face.v, ipd: face.ipd } : null;

    // A small copy at the working size, for the outline and the shape.
    const long = OUTLINE_DETAIL[this.quality];
    const size =
      this.width >= this.height
        ? { width: long, height: Math.round((long * this.height) / this.width) }
        : { width: Math.round((long * this.width) / this.height), height: long };
    if (this.small.width !== size.width || this.small.height !== size.height) {
      this.small.width = size.width;
      this.small.height = size.height;
    }
    this.smallContext.drawImage(slot, 0, 0, size.width, size.height);
    let mask = this.segmenter?.segment(this.small) ?? null;
    if (mask) {
      // The eyes must be "person": if the model consistently says otherwise, read it the other way round.
      // (Decided over many frames, so one odd frame can't swap person and room.)
      const atEyes = eyes ? maskAround(mask, size.width, size.height, { u: eyes.u, v: eyes.v, r: eyes.ipd * 0.9 }) : null;
      if (this.polarity.update(atEyes)) for (let i = 0; i < mask.length; i++) mask[i] = 1 - mask[i];
      // Fill small holes (a patterned shirt, glare on glasses) so the room doesn't show through you.
      mask = closeMask(mask, size.width, size.height, Math.max(2, Math.round(size.width * 0.015)));
    }
    this.stats.outline = Boolean(mask);
    // The room learns (when the depth comes back, from the refined outline) only from outlines
    // we're sure are the right way round (see MaskPolarity).
    slot.trusted = Boolean(mask) && this.polarity.trusted;
    slot.epoch = this.polarity.epoch;

    try {
      if (face?.triangles && !this.sentTriangles) {
        this.worker.postMessage({ type: 'faceTriangles', triangles: face.triangles });
        this.sentTriangles = true;
      }
      const mesh = eyes && face?.mesh ? face.mesh.slice() : null; // a copy: the tracker may hand out the same one twice
      const hands = mask ? this.locateHands().map((points) => points.slice()) : [];
      this.stats.hands = hands.length;
      const bitmap = await createImageBitmap(this.small);
      const transfer = [bitmap, ...(mask ? [mask.buffer] : []), ...(mesh ? [mesh.buffer] : []), ...hands.map((points) => points.buffer)];
      this.worker.postMessage({ type: 'frame', id, bitmap, mask, face: eyes, mesh, hands }, transfer);
    } catch (error) {
      this.pending.delete(id);
      slot.busy = false;
      console.warn('[holocall] could not capture a frame', error);
    }
  }

  #onMessage(data) {
    if (data.type === 'error') {
      // A failed frame frees its slot; keep going unless it keeps failing.
      const failed = this.pending.get(data.id);
      if (failed) failed.busy = false;
      this.pending.delete(data.id);
      console.warn('[holocall] shape frame failed:', data.message);
      this.errors = (this.errors || 0) + 1;
      if (this.errors > 10) {
        this.running = false;
        this.onError?.(new Error(data.message));
      }
      return;
    }
    if (data.type !== 'depth') return;
    this.errors = 0;

    const slot = this.pending.get(data.id);
    if (!slot) return;
    this.pending.delete(data.id);

    // Shape and outline → gray pixels at working size…
    const { width, height, depth, alpha } = data;
    if (this.depthCanvas.width !== width || this.depthCanvas.height !== height || !this.depthImage) {
      for (const canvas of [this.depthCanvas, this.alphaCanvas]) {
        canvas.width = width;
        canvas.height = height;
      }
      this.depthImage = this.depthContext.createImageData(width, height);
      this.alphaImage = this.alphaContext.createImageData(width, height);
    }
    for (const [values, image, context] of [
      [depth, this.depthImage, this.depthContext],
      [alpha, this.alphaImage, this.alphaContext],
    ]) {
      const rgba = image.data;
      for (let i = 0, p = 0; i < values.length; i++, p += 4) {
        const g = values[i];
        rgba[p] = g;
        rgba[p + 1] = g;
        rgba[p + 2] = g;
        rgba[p + 3] = 255;
      }
      context.putImageData(image, 0, 0);
    }

    if (data.mask && slot.trusted) this.onCapture?.(slot, data.mask, width, height, slot.epoch);

    // …then the outgoing frame: the color it came from, and beside it your shape (top) over your outline (bottom).
    if (this.running && slot.width === this.width && slot.height === this.height) {
      const context = this.context;
      const half = this.width / 2;
      context.imageSmoothingEnabled = true;
      context.imageSmoothingQuality = 'high';
      context.drawImage(slot, 0, 0, this.width, this.height);
      context.drawImage(this.depthCanvas, this.width, 0, half, this.height / 2);
      context.drawImage(this.alphaCanvas, this.width, this.height / 2, half, this.height / 2);
      this.track?.requestFrame?.();
    }
    slot.busy = false;

    const now = performance.now();
    this.frameTimes.push(now);
    while (this.frameTimes.length && now - this.frameTimes[0] > 1000) this.frameTimes.shift();
    this.stats.fps = this.frameTimes.length;
    this.stats.ms = this.stats.ms ? this.stats.ms * 0.9 + data.ms * 0.1 : data.ms;
    this.stats.width = width;
    this.stats.height = height;
    this.stats.faced = data.faced;
  }
}
