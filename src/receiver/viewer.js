// Head-coupled viewing, with Holopane (github.com/AndyFreire/holopane): your
// screen becomes a window onto them. Move your head and you see around them,
// as if they were sitting right behind the glass.
//
// Where your eyes are comes from the face tracker you already run for your
// own 3D (faceLocator.js), on the same camera picture, so there's no second
// tracker. Holopane turns that into a viewpoint: it steadies your eye
// position, predicts it a little ahead to hide the camera's delay, takes
// wherever you sit when it starts as "straight on", and builds the off-axis
// ("window") projection.
//
// Only YOUR VIEW moves. The person you're looking at is shaped entirely by
// their own camera; your head never moves, turns or reshapes them. The glass
// sits at their face (the point you orbit around), so their face stays put
// while their room shifts behind them as you move.
//
// Two directions:
//   - window: the view moves the way your head does, like looking through a
//     window. Right for a call.
//   - mirror: for looking at YOURSELF. The you on screen moves with your head,
//     so a window cancels out and you only ever see yourself straight on.
//     Instead, leaning swings the view around you the opposite way, several
//     times as far as you lean, like turning a hand mirror: lean a little to
//     one side and you see the side of your face.
//
// And the view never shows past the edges of what their camera saw: where
// moving your head would, it zooms in just enough instead (and where their
// camera cut them off, layers.js fades them out softly).

import * as THREE from 'three';
import { estimateEyePosition, HeadTracker, HolopaneView, measureEyes, offAxisFrustum } from 'holopane';

/** Mirror: how many times as far the view swings as your head leans (angles), and how far at most (radians). */
const MIRROR_GAIN = 3;
const MIRROR_MAX = { yaw: 0.6, pitch: 0.35 };

/** How far behind the glass (their face) the view keeps within their picture: their head, shoulders and chest (cm). */
const REACH = 30;

/** How strongly your head moves the view, by setting. 1 = natural: the angles match your real head movement. */
export const HEAD_TRACKING = {
  off: 0,
  subtle: 0.5,
  natural: 1,
  strong: 1.6,
};

/** Holopane's head tracker, fed with face tracker results we already have instead of its own camera. */
class SharedHeadTracker extends HeadTracker {
  constructor(options) {
    super({ wasmPath: '', modelPath: '', ...options });
    this.active = false;
  }

  get running() {
    return this.active;
  }

  preload() {
    return Promise.resolve(null);
  }

  async start() {
    this.active = true;
  }

  stop() {
    this.active = false;
    this.latest.hasFace = false;
  }

  /** One fresh face tracker result: 478 points (x, y 0..1 of a width × height picture; z in picture widths). */
  push(mesh, width, height, time) {
    const landmarks = [];
    for (const i of [33, 133, 362, 263]) landmarks[i] = { x: mesh[i * 3], y: mesh[i * 3 + 1], z: mesh[i * 3 + 2] };
    const eyes = measureEyes(landmarks, width, height);
    const mm = estimateEyePosition(eyes, width, height, { fovDegrees: this.fovDegrees });
    const raw = { x: mm.x / 10, y: mm.y / 10, z: mm.z / 10 };
    if (time - this.latest.lastSeen > 500) this.smoother.reset();
    this.smoother.push(raw, time);
    this.latest.rawEyeCm = raw;
    if (this.smoother.value) {
      this.latest.eyeCm = this.smoother.value;
      this.latest.velocity = this.smoother.velocity;
      this.latest.sampleTime = this.smoother.time;
    }
    this.frameTimes.push(time);
    while (this.frameTimes.length && time - this.frameTimes[0] > 1000) this.frameTimes.shift();
    this.latest.fps = this.frameTimes.length;
    this.latest.hasFace = true;
    this.latest.lastSeen = time;
  }
}

export class HeadCoupledView {
  /**
   * @param {object} options
   * @param {HTMLElement} options.element  the canvas (the window)
   * @param {number} options.cameraFov  assumed webcam field of view, degrees, long side
   */
  constructor({ element, cameraFov }) {
    this.view = new HolopaneView({ element, pointer: false, tilt: false, cameraFov, steadiness: 0.8, depthResponse: 0.3 });
    this.view.tracker = new SharedHeadTracker({ fovDegrees: cameraFov, steadiness: 0.8 });
    this.view.tracker.active = true;
    this.view.recenter();
    this.lastTime = 0;
    this.offset = new THREE.Vector3();
    /** Your eye, relative to straight on, in cm (after Holopane's steadying), for the stats. */
    this.eye = { x: 0, y: 0, z: 0 };
    this.zoom = 1;
  }

  /** Feed a face tracker result (only new ones count). */
  push(face, width, height) {
    if (!face?.mesh || !(face.time > this.lastTime) || !width || !height) return;
    this.lastTime = face.time;
    this.view.tracker.push(face.mesh, width, height, face.time);
  }

  /** Take where you are now as straight on. */
  recenter() {
    this.view.recenter();
  }

  /** What's driving the view: 'face' or 'rest'. */
  get source() {
    return this.view.source;
  }

  /**
   * Place `viewCamera` for this frame: `baseCamera`'s view (where the orbit has it, looking at
   * `target`), seen from where your eyes are, through a window at `target` exactly the size of
   * what `baseCamera` sees there. At rest (straight on, or with strength 0), it's `baseCamera`'s view.
   */
  /**
   * @param {object} options
   * @param {number} options.strength  HEAD_TRACKING value
   * @param {boolean} [options.mirror]  move the view the opposite way to your head (see above)
   * @param {{tanX:number, tanY:number}} [options.picture]  their camera's view (homeView): don't look past its edges
   */
  apply(baseCamera, target, viewCamera, { strength, mirror = false, picture = null }, now = performance.now()) {
    const state = this.view.update(1, 10000, now);
    const rest = this.view.neutral?.z ?? this.view.calibration?.provisional?.z ?? this.view.restDistanceCm;
    const distance = baseCamera.position.distanceTo(target);
    if (mirror) return this.#swing(baseCamera, target, viewCamera, state.eye, rest, strength);
    // Your real head moves this many cm per cm in the scene: the same viewing angles as in real life.
    const k = (distance / rest) * strength;
    const side = mirror ? -1 : 1;
    const x = state.eye.x * k * side;
    const y = state.eye.y * k * side;
    const z = (state.eye.z - rest) * k;
    this.eye = { x: state.eye.x, y: state.eye.y, z: state.eye.z - rest };

    let halfHeight = distance * Math.tan(THREE.MathUtils.degToRad(baseCamera.fov / 2));
    let halfWidth = halfHeight * baseCamera.aspect;
    if (picture) {
      // Don't look past the edges of their picture (or past what shows when you sit still, if that's
      // more): for anything up to REACH behind the glass, zoom in just enough instead.
      const reachWidth = Math.max(halfWidth, picture.tanX * distance);
      const reachHeight = Math.max(halfHeight, picture.tanY * distance);
      const eyeDistance = Math.max(baseCamera.near * 2, distance + z);
      let zoom = 1;
      for (const depth of [REACH / 2, REACH]) {
        const theirs = 1 + depth / distance; // how much their camera's view widens by this depth
        const yours = 1 + depth / eyeDistance; // and yours
        zoom = Math.min(
          zoom,
          (reachWidth * theirs - (Math.abs(x) * depth) / eyeDistance) / (halfWidth * yours),
          (reachHeight * theirs - (Math.abs(y) * depth) / eyeDistance) / (halfHeight * yours),
        );
      }
      zoom = Math.max(0.6, Math.min(1, zoom));
      halfWidth *= zoom;
      halfHeight *= zoom;
      this.zoom = zoom;
    }
    const near = baseCamera.near;
    const far = baseCamera.far;
    const frustum = offAxisFrustum({ x, y, z: distance + z }, halfWidth * 2, halfHeight * 2, near, far);

    viewCamera.quaternion.copy(baseCamera.quaternion);
    this.offset.set(x, y, z).applyQuaternion(baseCamera.quaternion);
    viewCamera.position.copy(baseCamera.position).add(this.offset);
    viewCamera.near = near;
    viewCamera.far = far;
    viewCamera.projectionMatrix.makePerspective(frustum.left, frustum.right, frustum.top, frustum.bottom, near, far);
    viewCamera.projectionMatrixInverse.copy(viewCamera.projectionMatrix).invert();
    viewCamera.updateMatrixWorld(true);
  }

  // Mirror: swing the view around `target`, the opposite way to your head and MIRROR_GAIN times as far.
  #swing(baseCamera, target, viewCamera, eye, rest, strength) {
    this.eye = { x: eye.x, y: eye.y, z: eye.z - rest };
    this.zoom = 1;
    const gain = MIRROR_GAIN * strength;
    const yaw = THREE.MathUtils.clamp(-gain * Math.atan2(eye.x, rest), -MIRROR_MAX.yaw, MIRROR_MAX.yaw);
    const pitch = THREE.MathUtils.clamp(-gain * Math.atan2(eye.y, rest), -MIRROR_MAX.pitch, MIRROR_MAX.pitch);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(baseCamera.quaternion);
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(baseCamera.quaternion);
    this.offset.copy(baseCamera.position).sub(target);
    this.offset.applyAxisAngle(up, yaw).applyAxisAngle(right.applyAxisAngle(up, yaw), -pitch);
    viewCamera.position.copy(target).add(this.offset);
    viewCamera.up.copy(up);
    viewCamera.lookAt(target);
    viewCamera.fov = baseCamera.fov;
    viewCamera.aspect = baseCamera.aspect;
    viewCamera.near = baseCamera.near;
    viewCamera.far = baseCamera.far;
    viewCamera.updateProjectionMatrix();
    viewCamera.updateMatrixWorld(true);
  }
}
