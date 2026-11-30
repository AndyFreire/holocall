// Builds the room plate (the part of the room you're hiding, filled in), off
// the main thread. Everything the camera has seen of the room is used as it
// was seen (the room model keeps it in step with the camera's exposure); what
// was never seen is filled one of two ways, chosen in Settings → Room fill:
//   - smooth (default): the colors around the gap, spread smoothly across it.
//     It never invents anything, so it can't paint a ghost of you or your
//     clothes; it reads as an out-of-focus wall.
//   - ai: MI-GAN (Picsart AI Research, MIT, ~28 MB, run on the GPU through
//     ONNX Runtime Web) paints the gap, but only its fine texture is kept, on
//     top of the smooth fill. Its big shapes, where it tends to regrow a head
//     or a shoulder from what's at the gap's edge, are dropped.
//
// Messages in:  { type: 'load', fill: 'smooth'|'ai' }
//               { type: 'build', id, rgba: Uint8ClampedArray, keep, now: Uint8Array, stamp: Float32Array, width, height }
//                 (keep: 255 = room seen, 0 = never seen; now: 255 = in view right now; stamp: when last seen)
// Messages out: { type: 'ready', fill: 'smooth'|'ai' }   (what's actually available)
//               { type: 'built', id, rgba, width, height, ms }
//               { type: 'error', id?, message }

import { composeRoom } from './depthMath.js';
import { boxBlur } from '../shared/imageMath.js';

const MIGAN_URL = 'https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx';
const CACHE = 'holocall-models';

let fill = 'smooth';
let ort = null;
let inpainter = null;

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(() => handle(data));
};

async function handle(data) {
  try {
    if (data.type === 'load') await load(data);
    else if (data.type === 'build') build(data);
  } catch (error) {
    self.postMessage({ type: 'error', id: data.id, message: error?.message || String(error) });
  }
}

/** Fetch once, then serve from the browser's cache (models are big). */
async function cachedFetch(url) {
  try {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await cache.put(url, response.clone());
    return new Uint8Array(await response.arrayBuffer());
  } catch (error) {
    if (error?.message?.startsWith('HTTP')) throw error;
    const response = await fetch(url); // no Cache Storage here: plain fetch
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  }
}

async function load({ fill: wanted = 'smooth' }) {
  fill = wanted === 'ai' ? 'ai' : 'smooth';
  if (fill === 'ai' && !inpainter) {
    try {
      ort ??= await import('onnxruntime-web/webgpu');
      const bytes = await cachedFetch(MIGAN_URL);
      for (const executionProviders of [['webgpu'], ['wasm']]) {
        try {
          inpainter = await ort.InferenceSession.create(bytes, { executionProviders });
          break;
        } catch (error) {
          console.warn(`[holocall] room fill AI (${executionProviders[0]}) failed to start`, error);
        }
      }
    } catch (error) {
      console.warn('[holocall] room fill AI unavailable; using the smooth fill', error);
    }
  }
  self.postMessage({ type: 'ready', fill: fill === 'ai' && inpainter ? 'ai' : 'smooth' });
}

async function build({ id, rgba, keep, now, stamp, width, height }) {
  const start = performance.now();
  const { rgba: out, unseen } = composeRoom({ rgba, keep, now, stamp, width, height });
  const holes = unseen.some((u) => u);
  if (holes && fill === 'ai' && inpainter) {
    try {
      const painted = await inpaint(rgba, keep, width, height);
      // Keep only the AI's fine texture (its picture minus a blurred copy of itself), on the smooth fill.
      const radius = Math.max(2, Math.round(width / 100));
      for (let c = 0; c < 3; c++) {
        const channel = new Float32Array(width * height);
        for (let i = 0; i < channel.length; i++) channel[i] = painted[i * 4 + c];
        const blurred = boxBlur(channel, width, height, radius);
        for (let i = 0; i < channel.length; i++) if (unseen[i]) out[i * 4 + c] += 0.7 * (channel[i] - blurred[i]);
      }
    } catch (error) {
      console.warn('[holocall] room fill AI failed; using the smooth fill', error);
    }
  }
  self.postMessage({ type: 'built', id, rgba: out, width, height, ms: performance.now() - start }, [out.buffer]);
}

/** MI-GAN pipeline: image uint8 [1,3,H,W] + mask uint8 [1,1,H,W] (255 keep, 0 fill) → result uint8 [1,3,H,W]. */
async function inpaint(rgba, keep, width, height) {
  const plane = width * height;
  const image = new Uint8Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    image[i] = rgba[i * 4];
    image[plane + i] = rgba[i * 4 + 1];
    image[2 * plane + i] = rgba[i * 4 + 2];
  }
  const feeds = {
    [inpainter.inputNames[0]]: new ort.Tensor('uint8', image, [1, 3, height, width]),
    [inpainter.inputNames[1]]: new ort.Tensor('uint8', Uint8Array.from(keep), [1, 1, height, width]),
  };
  const results = await inpainter.run(feeds);
  const out = results[inpainter.outputNames[0]].data;
  const painted = new Uint8ClampedArray(4 * plane);
  for (let i = 0; i < plane; i++) {
    painted[i * 4] = out[i];
    painted[i * 4 + 1] = out[plane + i];
    painted[i * 4 + 2] = out[2 * plane + i];
    painted[i * 4 + 3] = 255;
  }
  return painted;
}
