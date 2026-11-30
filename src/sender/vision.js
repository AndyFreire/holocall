// Google MediaPipe's WebAssembly runtime, loaded once and shared by the face
// locator and the person segmenter.

import { FilesetResolver } from '@mediapipe/tasks-vision';

/** Where the runtime loads from. Pinned to the installed version. */
export const MEDIAPIPE_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';

let fileset = null;

export function visionFileset() {
  fileset ??= FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);
  return fileset;
}

/** Create a MediaPipe task on the GPU, falling back to the CPU. */
export async function createTask(TaskClass, options, label = 'MediaPipe task') {
  const files = await visionFileset();
  const make = (delegate) => TaskClass.createFromOptions(files, { ...options, baseOptions: { ...options.baseOptions, delegate } });
  try {
    return await make('GPU');
  } catch (error) {
    console.warn(`[holocall] ${label} on the GPU failed, using the CPU`, error);
    return make('CPU');
  }
}
