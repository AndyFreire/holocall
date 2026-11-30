// The room plate: a still photo of the room behind you, with you removed
// and the part you're hiding filled in. The other side draws your room as an
// upright wall behind the live you. Wherever their view can see the room
// directly, they use your LIVE video for its color (see layers.js); this photo
// only matters for the part right behind you, which they see when they look
// around you.
//
// How it's built, all on your side:
//   1. Learn: every few camera frames, pixels that are clearly room (just
//      outside your outline, several times in a row) update a running picture
//      of the room. Moving around reveals more of it. (BackgroundModel in
//      depthMath.js: this is what keeps a ghost of you off the wall.)
//   2. Fill: what's never been seen (behind you, if you haven't moved) is
//      filled in by roomWorker.js: smoothly by default, or with AI texture
//      (Settings → Room fill). Everything seen is used as seen, kept in step
//      with the camera's exposure.
//   3. Send: a JPEG (~60 KB), first after a moment, then every few seconds.

import { BackgroundModel, dilateMask } from './depthMath.js';

const PLATE_LONG_SIDE = 640;
const OBSERVE_EVERY = 3; // camera frames between updates
const FIRST_BUILD_MS = 1200;
const REBUILD_MS = 6000;
const MIN_SEEN = 0.15; // need at least this much of the room seen before building
const MARGIN = 0.025; // around your (refined) outline that never counts as room, as a fraction of the picture width

export class RoomPlate {
  /**
   * @param {object} options
   * @param {'smooth'|'ai'} [options.fill='smooth']  how the part behind you is filled in
   * @param {(plate: {color: ArrayBuffer, version: number}) => void} options.onPlate
   */
  constructor({ fill = 'smooth', onPlate }) {
    this.fill = fill;
    this.onPlate = onPlate;
    this.canvas = document.createElement('canvas');
    this.context = this.canvas.getContext('2d', { willReadFrequently: true });
    this.model = null; // BackgroundModel at plate size
    this.person = null; // this frame's person mask (with margin) at plate size
    this.epoch = 0;
    this.frames = 0;
    this.startedAt = performance.now();
    this.lastBuild = 0;
    this.building = false;
    this.version = 0;
    this.nextId = 1;
    this.pending = new Map();
    this.filling = ''; // what the worker actually uses: 'smooth' | 'ai'
    this.lastMs = 0;
  }

  load() {
    this.worker = new Worker(new URL('./roomWorker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = (event) => this.#onMessage(event.data);
    this.setFill(this.fill);
  }

  /** 'smooth' | 'ai': how the part behind you is filled in. The AI model (~28 MB) loads the first time it's chosen. */
  setFill(fill) {
    this.fill = fill === 'ai' ? 'ai' : 'smooth';
    this.filling = '';
    this.worker?.postMessage({ type: 'load', fill: this.fill });
    this.lastBuild = 0; // rebuild soon with the new fill
    this.startedAt = performance.now();
  }

  /** How much of the room has been seen so far (0..1). */
  get seenFraction() {
    return this.model?.seenFraction ?? 0;
  }

  /**
   * Called by the sender for each captured frame.
   * @param {HTMLCanvasElement} picture  the full camera picture being sent
   * @param {Float32Array} mask          person probability at the AI's input size (already cleaned up)
   * @param {number} [epoch=0]           changes if the outline was being read the wrong way round: start over
   */
  observe(picture, mask, maskWidth, maskHeight, epoch = 0) {
    if (epoch !== this.epoch) {
      this.epoch = epoch;
      this.model = null; // anything learned before may have you in it
    }
    if (!this.worker || ++this.frames % OBSERVE_EVERY) return;

    const aspect = picture.width / picture.height;
    const width = aspect >= 1 ? PLATE_LONG_SIDE : Math.round(PLATE_LONG_SIDE * aspect);
    const height = aspect >= 1 ? Math.round(PLATE_LONG_SIDE / aspect) : PLATE_LONG_SIDE;
    if (width !== this.canvas.width || height !== this.canvas.height || !this.model) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.model = new BackgroundModel(width, height);
      this.person = new Uint8Array(width * height);
    }
    this.context.drawImage(picture, 0, 0, width, height);
    const pixels = this.context.getImageData(0, 0, width, height).data;

    // You, plus a wide margin (hair, soft edges, movement), never count as room.
    const grown = dilateMask(mask, maskWidth, maskHeight, Math.max(3, Math.round(maskWidth * MARGIN)));
    const person = this.person;
    for (let y = 0; y < height; y++) {
      const row = Math.min(maskHeight - 1, Math.floor(((y + 0.5) / height) * maskHeight)) * maskWidth;
      for (let x = 0; x < width; x++) {
        person[y * width + x] = grown[row + Math.min(maskWidth - 1, Math.floor(((x + 0.5) / width) * maskWidth))] >= 0.15 ? 1 : 0;
      }
    }
    this.model.observe(pixels, person);

    const now = performance.now();
    const due = this.lastBuild ? now - this.lastBuild > REBUILD_MS : now - this.startedAt > FIRST_BUILD_MS;
    if (due && !this.building) this.#build();
  }

  async #build() {
    if (this.seenFraction < MIN_SEEN) return;
    this.building = true;
    this.lastBuild = performance.now();
    const { width, height } = this.canvas;
    const { rgba, keep, now, stamp } = this.model.snapshot();
    try {
      const built = await this.#request({ type: 'build', rgba, keep, now, stamp, width, height }, [rgba.buffer, keep.buffer, now.buffer, stamp.buffer]);
      const plate = {
        color: await encodeImage(built.rgba, built.width, built.height, 'image/jpeg'),
        version: ++this.version,
      };
      this.lastMs = built.ms;
      this.onPlate?.(plate);
    } catch (error) {
      console.warn('[holocall] room plate build failed', error);
    } finally {
      this.building = false;
    }
  }

  #request(message, transfer) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  #onMessage(data) {
    if (data.type === 'ready') {
      this.filling = data.fill;
      return;
    }
    const waiting = this.pending.get(data.id);
    if (!waiting) return;
    this.pending.delete(data.id);
    if (data.type === 'error') waiting.reject(new Error(data.message));
    else waiting.resolve(data);
  }

  stop() {
    this.worker?.terminate();
    this.worker = null;
  }
}

async function encodeImage(rgba, width, height, type) {
  const canvas = new OffscreenCanvas(width, height);
  canvas.getContext('2d').putImageData(new ImageData(rgba, width, height), 0, 0);
  const blob = await canvas.convertToBlob({ type, quality: 0.88 });
  return blob.arrayBuffer();
}
