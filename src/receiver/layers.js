// The receiving side: the other person and their room as two layers of 3D,
// drawn with Three.js.
//
//   Person: their live video, rotoscoped (the outline their side sends), on a
//   smooth surface: a dense mesh whose every vertex is pushed back along its
//   camera ray by the shape their side sends (face mesh in a head, on a
//   rounded body; see faceShape.js). The video is sampled at full resolution,
//   and the outline fades out over a pixel or two, so the edge is clean. A
//   continuous surface can't tear.
//
//   Room: an upright wall behind them. Wherever their camera sees the room,
//   it's colored from their live video; on and right around them, from the
//   room plate their side sends every few seconds (the room with them removed
//   and that part filled in), which is what you see when you look around
//   them. Past the edges of their camera's view, the room carries on as its
//   own reflection, more and more out of focus the farther out (so it reads
//   as more of the same room, not stretched streaks), and fades softly into
//   the backdrop well beyond. Optionally the room is a little
//   out of focus, like a portrait lens (setRoomFocus): it makes them stand
//   out, and the filled-in part behind them blends in.
//
// Both are turned upright by the same angle (their camera usually looks up at
// them; their face tracker measures by how much: setFaceTilt).
//
// A small GPU pass first turns each incoming video frame into a "field": per
// cell, their relative distance and the outline's opacity, calmed a little
// over time.

import * as THREE from 'three';
import { DECODE_DISTANCE_GLSL, DISTANCE_RANGE, PERSON_MIN_ENCODED } from '../shared/protocol.js';

const ROOM_MARGIN = 0.3; // the wall carries on this far past their picture (fraction of it), as its own reflection, fading out
const EDGE_BLUR = 1; // out there, how out of focus it gets: blur radius per distance past the edge
const EDGE_WIDTH = 256; // the small copy of the room it's drawn from
const WALL_KNEE = 0.08; // within this much of their room (relative distance), they ease in toward it rather than reach it

const FULLSCREEN_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// Where things are in the packed video (see protocol.js): the color picture
// takes the left two thirds; the shape the top of the right third, the
// outline its bottom. Samples stay a texel and a half inside each part, so
// neighbors (and video compression across the borders) don't bleed in.
const PACKING_GLSL = /* glsl */ `
  uniform vec2 uTexel;      // one texel of the packed video
  vec2 colorAt(vec2 uv) {
    return vec2(clamp(uv.x * 2.0 / 3.0, uTexel.x, 2.0 / 3.0 - 1.5 * uTexel.x), clamp(uv.y, uTexel.y, 1.0 - uTexel.y));
  }
  vec2 shapeAt(vec2 uv) {
    return vec2(clamp(2.0 / 3.0 + uv.x / 3.0, 2.0 / 3.0 + 1.5 * uTexel.x, 1.0 - uTexel.x), clamp(0.5 + uv.y * 0.5, 0.5 + 1.5 * uTexel.y, 1.0 - uTexel.y));
  }
  vec2 outlineAt(vec2 uv) {
    return vec2(clamp(2.0 / 3.0 + uv.x / 3.0, 2.0 / 3.0 + 1.5 * uTexel.x, 1.0 - uTexel.x), clamp(uv.y * 0.5, uTexel.y, 0.5 - 1.5 * uTexel.y));
  }
`;

// The field: r = relative distance (0 = no shape here), g = opacity, b = the
// distance smoothed over a few cells (for shading: the shape picture's 8-bit
// steps would otherwise show as ripples). A little temporal calm on the shape
// (small changes only; real movement passes).
const FIELD_FRAGMENT = /* glsl */ `
  uniform sampler2D uVideo;
  uniform sampler2D uPrevious;
  uniform float uFirst;
  uniform vec2 uSmooth;     // between the smoothing taps (picture uv)
  varying vec2 vUv;
  ${PACKING_GLSL}
  ${DECODE_DISTANCE_GLSL}
  void main() {
    float encoded = texture2D(uVideo, shapeAt(vUv)).r;
    float alpha = texture2D(uVideo, outlineAt(vUv)).r;
    float s = encoded < ${PERSON_MIN_ENCODED.toFixed(4)} ? 0.0 : decodeDistance(encoded);
    if (s > 0.0 && uFirst < 0.5) {
      float before = texture2D(uPrevious, vUv).r;
      if (before > 0.0 && abs(s - before) < 0.04 * before) s = mix(before, s, 0.5);
    }
    float sum = 0.0;
    float count = 0.0;
    for (int j = -2; j <= 2; j++) {
      for (int i = -2; i <= 2; i++) {
        float e = texture2D(uVideo, shapeAt(vUv + vec2(float(i), float(j)) * uSmooth)).r;
        if (e >= ${PERSON_MIN_ENCODED.toFixed(4)}) {
          sum += decodeDistance(e);
          count += 1.0;
        }
      }
    }
    gl_FragColor = vec4(s, alpha, count > 0.0 ? sum / count : 0.0, 1.0);
  }
`;

// Geometry shared by both layers (the same math as viewGeometry.js).
// uView: tanX, tanY, P, mirror (±1)    uLook: relief (cm per unit), wall (relative distance), pop (cm), tilt (radians)
const GEOMETRY_GLSL = /* glsl */ `
  uniform vec4 uView;
  uniform vec4 uLook;
  float depthZ(float s) {
    float d = s - 1.0;
    return d >= 0.0 ? -d * uLook.x : min(-d * uLook.x, uLook.z);
  }
  vec3 rayPoint(vec2 uv, float z) {
    float along = (uView.z - z) / uView.z;
    return vec3((uv - 0.5) * 2.0 * uView.xy * uView.z * along, z);
  }
  vec3 upright(vec3 p) {
    float c = cos(uLook.w);
    float s = sin(uLook.w);
    return vec3(p.x * uView.w, c * p.y - s * p.z, s * p.y + c * p.z);
  }
`;

const PERSON_VERTEX = /* glsl */ `
  uniform sampler2D uField;
  uniform vec2 uCell;       // one grid cell (picture uv)
  uniform vec2 uEdge;       // how far they carry on past the edges of their picture (uv), fading out
  varying vec2 vUv;         // their picture: 0..1 (outside = past its edges)
  varying vec3 vNormal;     // their surface's normal (world)
  varying vec3 vWorld;      // and position (world)
  ${GEOMETRY_GLSL}
  // A person's depth range (no spikes); and always in front of their room, easing in toward it
  // rather than flattened against it when it's set near.
  float inFront(float s) {
    s = clamp(s, ${DISTANCE_RANGE.nearest.toFixed(2)}, ${DISTANCE_RANGE.farthest.toFixed(2)});
    float limit = uLook.y - 0.03;
    float start = limit - ${WALL_KNEE.toFixed(2)};
    return s < start ? s : limit - ${WALL_KNEE.toFixed(2)} * exp((start - s) / ${WALL_KNEE.toFixed(2)});
  }
  float shapeAt(vec2 uv) {
    vec2 inside = clamp(uv, 0.0, 1.0);
    float s = texture2D(uField, inside).r;
    if (s <= 0.0) {
      // Past the shape: borrow a neighbor's, so nothing stretches (these are transparent anyway).
      for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) s = max(s, texture2D(uField, clamp(inside + vec2(float(i), float(j)) * uCell, 0.0, 1.0)).r);
      }
      if (s <= 0.0) s = 1.2;
    }
    return inFront(s);
  }
  vec3 surfaceAt(vec2 uv) {
    return rayPoint(uv, depthZ(shapeAt(uv)));
  }
  // The same, smoothed (for shading).
  vec3 smoothSurfaceAt(vec2 uv) {
    float s = texture2D(uField, clamp(uv, 0.0, 1.0)).b;
    if (s <= 0.0) s = shapeAt(uv);
    return rayPoint(uv, depthZ(inFront(s)));
  }
  void main() {
    vec2 pic = uv * (1.0 + 2.0 * uEdge) - uEdge;
    vUv = pic;
    vec3 p = surfaceAt(pic);
    // The surface's slope, from its neighbors, for shading.
    vec3 across = smoothSurfaceAt(pic + vec2(2.0 * uCell.x, 0.0)) - smoothSurfaceAt(pic - vec2(2.0 * uCell.x, 0.0));
    vec3 down = smoothSurfaceAt(pic + vec2(0.0, 2.0 * uCell.y)) - smoothSurfaceAt(pic - vec2(0.0, 2.0 * uCell.y));
    vec3 n = normalize(cross(across, down));
    if (n.z < 0.0) n = -n; // facing their camera
    vNormal = normalize(mat3(modelMatrix) * upright(n));
    vec4 world = modelMatrix * vec4(upright(p), 1.0);
    vWorld = world.xyz;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

const PERSON_FRAGMENT = /* glsl */ `
  uniform sampler2D uVideo;
  uniform float uSoft;      // 0: the solid pass (writes depth), 1: the soft-edge pass (blended)
  uniform vec2 uEdge;
  uniform vec2 uShading;    // x: how much light and shade (0 = the video as is), y: hologram edge glow
  varying vec2 vUv;
  varying vec3 vNormal;
  varying vec3 vWorld;
  ${PACKING_GLSL}
  void main() {
    vec2 inside = clamp(vUv, 0.0, 1.0);
    float alpha = texture2D(uVideo, outlineAt(inside)).r; // the outline, at its own resolution
    // Where their camera cut them off (the top of a head, the shoulders), carrying on a little and fading.
    vec2 outside = max(-vUv, vUv - 1.0);
    float beyond = max(max(outside.x / uEdge.x, outside.y / uEdge.y), 0.0);
    alpha *= 1.0 - smoothstep(0.0, 1.0, beyond);
    vec3 color = texture2D(uVideo, colorAt(inside)).rgb;
    if (uShading.x > 0.0 || uShading.y > 0.0) {
      vec3 n = normalize(vNormal);
      vec3 toEye = normalize(cameraPosition - vWorld);
      if (dot(n, toEye) < 0.0) n = -n;
      // A soft key light from the upper left, fixed in their space: as you look around them, light
      // and shade stay on their face and body, which shows their shape.
      float key = max(dot(n, normalize(vec3(-0.45, 0.55, 0.7))), 0.0);
      color *= mix(1.0, 0.62 + 0.55 * key, uShading.x);
      // Hologram: a cool glow where the surface turns away from you.
      float rim = pow(1.0 - max(dot(n, toEye), 0.0), 2.5);
      color += vec3(0.35, 0.75, 1.0) * rim * uShading.y;
    }
    if (uSoft < 0.5) {
      if (alpha < 0.97) discard;
      gl_FragColor = vec4(color, 1.0);
    } else {
      if (alpha >= 0.97 || alpha < 0.02) discard;
      gl_FragColor = vec4(color, alpha);
    }
  }
`;

const ROOM_VERTEX = /* glsl */ `
  uniform vec2 uMargin;     // how far the wall carries on past their picture (uv units)
  varying vec2 vUv;         // their picture: 0..1 (outside = past its edges)
  ${GEOMETRY_GLSL}
  void main() {
    vec2 pic = uv * (1.0 + 2.0 * uMargin) - uMargin;
    vUv = pic;
    // Where this pixel's ray meets an upright wall (see uprightWallPoint in viewGeometry.js).
    float c = cos(uLook.w);
    float sn = sin(uLook.w);
    float z0 = depthZ(uLook.y);
    float k = (pic.y - 0.5) * 2.0 * uView.y;
    float denominator = c - sn * k;
    float z = denominator > 0.05 ? (c * z0 - sn * k * uView.z) / denominator : z0;
    vec3 p = upright(rayPoint(pic, z));
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  }
`;

// Their room's color at a point of their picture: the live video, except on
// and right around them, where it's the room plate.
const ROOM_COLOR_GLSL = /* glsl */ `
  uniform sampler2D uVideo;
  uniform sampler2D uPlate;
  uniform sampler2D uField;
  uniform vec2 uReach;      // around the person where the room shows the plate, not live video (uv units)
  uniform float uHasPlate;
  ${PACKING_GLSL}
  float personHere(vec2 uv) {
    return texture2D(uField, clamp(uv, 0.0, 1.0)).g > 0.02 ? 1.0 : 0.0;
  }
  float nearPerson(vec2 uv) {
    float near = personHere(uv);
    float far = 0.0;
    for (int k = 0; k < 8; k++) {
      float angle = float(k) * 0.7853982;
      vec2 direction = vec2(cos(angle), sin(angle));
      near = max(near, personHere(uv + direction * uReach * 0.5));
      far = max(far, personHere(uv + direction * uReach));
    }
    return max(near, 0.5 * far);
  }
  vec3 roomColor(vec2 uv) {
    vec3 live = texture2D(uVideo, colorAt(uv)).rgb;
    vec3 photo = texture2D(uPlate, uv).rgb;
    return mix(live, photo, uHasPlate * nearPerson(uv));
  }
`;

// The room as a flat picture (for blurring, and for carrying it on past its edges).
const ROOM_COLOR_FRAGMENT = /* glsl */ `
  varying vec2 vUv;
  ${ROOM_COLOR_GLSL}
  void main() {
    gl_FragColor = vec4(roomColor(vUv), 1.0);
  }
`;

// One direction of a Gaussian blur (run across, then down).
const BLUR_FRAGMENT = /* glsl */ `
  uniform sampler2D uSource;
  uniform vec2 uStep;       // between taps (uv units, along the blur's direction)
  uniform float uSigma;     // in taps
  varying vec2 vUv;
  void main() {
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int k = -12; k <= 12; k++) {
      float t = float(k);
      float w = exp(-0.5 * t * t / (uSigma * uSigma));
      sum += texture2D(uSource, clamp(vUv + uStep * t, 0.0, 1.0)).rgb * w;
      total += w;
    }
    gl_FragColor = vec4(sum / total, 1.0);
  }
`;

const ROOM_FRAGMENT = /* glsl */ `
  uniform vec2 uMargin;
  uniform vec3 uBackdrop;
  uniform sampler2D uRoomBlurred;
  uniform float uBlurred;   // 1: the room is out of focus (uRoomBlurred), 0: sharp
  uniform sampler2D uEdgeSource; // the room's colors, small, with mipmaps (for carrying it on past its edges)
  uniform vec2 uEdgeSize;   // its size, in texels
  uniform float uAspect;    // their picture's width / height
  varying vec2 vUv;
  ${ROOM_COLOR_GLSL}

  vec3 inFocus(vec2 uv) {
    return uBlurred > 0.5 ? texture2D(uRoomBlurred, uv).rgb : roomColor(uv);
  }

  void main() {
    vec2 outside = max(-vUv, vUv - 1.0);
    if (max(outside.x, outside.y) <= 0.0) {
      gl_FragColor = vec4(inFocus(vUv), 1.0);
      return;
    }
    // Past the edges of their picture: the room carries on as its own reflection (no stretched
    // streaks), more and more out of focus the farther out, then fades into the backdrop.
    vec2 mirrored = 1.0 - abs(1.0 - abs(vUv));
    vec2 out2 = max(outside, 0.0);
    float far = length(vec2(out2.x, out2.y / uAspect)); // how far out, in picture widths
    float radius = far * ${EDGE_BLUR.toFixed(2)} * uEdgeSize.x; // blur radius, in texels of the small copy
    float lod = log2(max(radius, 1.0));
    vec3 blurred = vec3(0.0);
    for (int k = 0; k < 4; k++) {
      // A few taps around the point smooth over the mip levels' blockiness.
      float angle = float(k) * 1.5707963 + 0.7853982;
      vec2 offset = vec2(cos(angle), sin(angle)) * 0.5 * radius / uEdgeSize;
      blurred += textureLod(uEdgeSource, clamp(mirrored + offset, 0.0, 1.0), lod).rgb;
    }
    blurred *= 0.25;
    vec3 color = mix(inFocus(mirrored), blurred, smoothstep(0.0, 0.025, far));
    float beyond = max(outside.x / uMargin.x, outside.y / uMargin.y);
    color = mix(color, uBackdrop, smoothstep(0.3, 1.0, beyond));
    gl_FragColor = vec4(color, 1.0);
  }
`;

/** How out of focus their room is: blur (standard deviation) as a fraction of their picture's width. */
export const ROOM_FOCUS = {
  sharp: 0,
  soft: 0.003,
  portrait: 0.009,
};
const ROOM_PASS_WIDTH = 640; // the blurred room is worked out at this size

/** Mesh detail presets: vertices across the long side of their picture. */
export const LAYER_DETAIL = {
  light: 320,
  balanced: 480,
  dense: 640,
};

/** Light and shade on them (key light amount, hologram edge glow), by setting. */
export const SHADING = {
  off: [0, 0],
  subtle: [0.45, 0],
  hologram: [0.55, 0.45],
};

const PERSON_EDGE = 0.06; // where their camera cut them off, they carry on this far (fraction of the picture), fading
const PERSON_REACH = 0.012; // around the person where the room shows the plate (fraction of width)
const MAX_TILT = (25 * Math.PI) / 180;

const fieldOptions = {
  type: THREE.HalfFloatType,
  format: THREE.RGBAFormat,
  minFilter: THREE.LinearFilter,
  magFilter: THREE.LinearFilter,
  depthBuffer: false,
  generateMipmaps: false,
};

/** A grid of vertices over 0..1 × 0..1 (uv = position), as triangles. */
function gridGeometry(columns, rows) {
  const positions = new Float32Array(columns * rows * 3);
  const uvs = new Float32Array(columns * rows * 2);
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < columns; i++) {
      const k = j * columns + i;
      uvs[k * 2] = i / (columns - 1);
      uvs[k * 2 + 1] = j / (rows - 1);
    }
  }
  const indices = new Uint32Array((columns - 1) * (rows - 1) * 6);
  let n = 0;
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < columns - 1; i++) {
      const a = j * columns + i;
      indices.set([a, a + 1, a + columns, a + 1, a + columns + 1, a + columns], n);
      n += 6;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3)); // placed in the vertex shader
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  return geometry;
}

/** Average color of an image, as a THREE.Color. */
function averageColor(source) {
  const small = document.createElement('canvas');
  small.width = 8;
  small.height = 8;
  const context = small.getContext('2d', { willReadFrequently: true });
  context.drawImage(source, 0, 0, 8, 8);
  const { data } = context.getImageData(0, 0, 8, 8);
  let r = 0;
  let g = 0;
  let b = 0;
  for (let i = 0; i < data.length; i += 4) {
    r += data[i];
    g += data[i + 1];
    b += data[i + 2];
  }
  const n = (data.length / 4) * 255;
  return new THREE.Color().setRGB(r / n, g / n, b / n, THREE.SRGBColorSpace);
}

export class LiveLayers extends THREE.Group {
  /**
   * @param {object} options
   * @param {keyof typeof LAYER_DETAIL} [options.detail='balanced']
   * @param {THREE.Color} options.backdrop  what's beyond their room
   */
  constructor({ detail = 'balanced', backdrop, focus = 'soft' }) {
    super();
    this.detail = detail;
    this.focus = ROOM_FOCUS[focus] !== undefined ? focus : 'soft';
    this.roomTargets = null;
    this.gridWidth = 0;
    this.gridHeight = 0;
    this.video = null;
    this.texture = null;
    this.fields = null;
    this.newFrame = false;
    this.firstFrame = true;
    this.hasRoom = false;
    this.roomTint = null;
    this.faceTilt = null;
    this.tilt = 0;
    this.backdrop = backdrop.clone();

    const blank = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1);
    blank.needsUpdate = true;
    this.blank = blank;
    this.roomToken = 0;
    const texel = { value: new THREE.Vector2(1 / 1920, 1 / 720) };
    this.fieldUniforms = { uVideo: { value: blank }, uTexel: texel, uPrevious: { value: null }, uFirst: { value: 1 }, uSmooth: { value: new THREE.Vector2(0.005, 0.009) } };
    this.passCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const passScene = (uniforms, fragmentShader) => {
      const scene = new THREE.Scene();
      const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ uniforms, vertexShader: FULLSCREEN_VERTEX, fragmentShader }));
      quad.frustumCulled = false;
      scene.add(quad);
      return scene;
    };
    this.fieldScene = passScene(this.fieldUniforms, FIELD_FRAGMENT);

    // Shared by both layers.
    const view = { value: new THREE.Vector4(0.637, 0.358, 55, 1) };
    const look = { value: new THREE.Vector4(55, 2, 16, 0) };
    this.view = view;
    this.look = look;
    const field = { value: blank };
    this.field = field;
    this.videoUniform = this.fieldUniforms.uVideo;

    // The room: a modest grid is plenty for a wall.
    this.roomUniforms = {
      uView: view,
      uLook: look,
      uVideo: this.videoUniform,
      uPlate: { value: blank },
      uField: field,
      uTexel: texel,
      uReach: { value: new THREE.Vector2(PERSON_REACH, PERSON_REACH) },
      uMargin: { value: new THREE.Vector2(ROOM_MARGIN, ROOM_MARGIN) },
      uHasPlate: { value: 0 },
      uBackdrop: { value: new THREE.Vector3() },
      uRoomBlurred: { value: blank },
      uBlurred: { value: 0 },
      uEdgeSource: { value: blank },
      uEdgeSize: { value: new THREE.Vector2(EDGE_WIDTH, 144) },
      uAspect: { value: 16 / 9 },
    };
    // The out-of-focus room: their room's colors as a flat picture, blurred across then down.
    const roomColorUniforms = {
      uVideo: this.videoUniform,
      uPlate: this.roomUniforms.uPlate,
      uField: field,
      uTexel: texel,
      uReach: this.roomUniforms.uReach,
      uHasPlate: this.roomUniforms.uHasPlate,
    };
    this.roomColorScene = passScene(roomColorUniforms, ROOM_COLOR_FRAGMENT);
    this.blurUniforms = { uSource: { value: blank }, uStep: { value: new THREE.Vector2() }, uSigma: { value: 1 } };
    this.blurScene = passScene(this.blurUniforms, BLUR_FRAGMENT);
    this.room = new THREE.Mesh(
      gridGeometry(129, 73),
      // It's behind them, always: it never hides any part of them (with the room set near, their
      // shoulders can reach past it).
      new THREE.ShaderMaterial({ uniforms: this.roomUniforms, vertexShader: ROOM_VERTEX, fragmentShader: ROOM_FRAGMENT, side: THREE.DoubleSide, depthWrite: false }),
    );
    this.room.frustumCulled = false;
    this.room.renderOrder = 0;
    this.add(this.room);

    // The person: drawn twice, solid parts first (they hide what's behind them), then the soft edge, blended.
    const edge = { value: new THREE.Vector2(PERSON_EDGE, PERSON_EDGE) };
    this.shading = { value: new THREE.Vector2(SHADING.subtle[0], SHADING.subtle[1]) };
    const shading = this.shading;
    const personUniforms = (soft) => ({
      uView: view,
      uLook: look,
      uVideo: this.videoUniform,
      uField: field,
      uTexel: texel,
      uCell: { value: new THREE.Vector2(1, 1) },
      uEdge: edge,
      uShading: shading,
      uSoft: { value: soft },
    });
    this.solidMaterial = new THREE.ShaderMaterial({
      uniforms: personUniforms(0),
      vertexShader: PERSON_VERTEX,
      fragmentShader: PERSON_FRAGMENT,
      side: THREE.DoubleSide,
    });
    this.softMaterial = new THREE.ShaderMaterial({
      uniforms: personUniforms(1),
      vertexShader: PERSON_VERTEX,
      fragmentShader: PERSON_FRAGMENT,
      side: THREE.DoubleSide,
      transparent: true,
      depthWrite: false,
    });
    this.person = null;
    this.personSoft = null;
    this.visible = false;
    this.setBackdrop(this.backdrop);
  }

  /** Use this <video> (playing the packed color + shape + outline stream) as the source. */
  setVideo(video) {
    this.video = video;
    this.texture?.dispose();
    this.texture = new THREE.VideoTexture(video);
    // Raw values: the shape and outline must not be gamma-converted, and the color is shown exactly as sent.
    this.texture.colorSpace = THREE.NoColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;
    this.videoUniform.value = this.texture;
    this.firstFrame = true;
    const watch = () => {
      if (this.video !== video) return;
      this.newFrame = true;
      video.requestVideoFrameCallback?.(watch);
    };
    if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(watch);
    else this.alwaysRefresh = true;
  }

  /** A room plate from the other side: { color: JPEG bytes }. */
  async setRoom({ color }) {
    const token = ++this.roomToken;
    const image = await createImageBitmap(new Blob([color], { type: 'image/jpeg' }), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    if (token !== this.roomToken) {
      image.close(); // cleared (or replaced) while it was decoding
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = image.width;
    canvas.height = image.height;
    canvas.getContext('2d').drawImage(image, 0, 0);
    image.close();
    const texture = new THREE.Texture(canvas);
    texture.colorSpace = THREE.NoColorSpace;
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    this.plateTexture?.dispose();
    this.plateTexture = texture;
    this.roomUniforms.uPlate.value = texture;
    this.roomUniforms.uHasPlate.value = 1;
    this.hasRoom = true;
    this.roomStale = true;
    this.roomTint = averageColor(canvas);
  }

  /** No room plate (until the next setRoom): the room shows only the live video. */
  clearRoom() {
    this.roomToken++;
    this.plateTexture?.dispose();
    this.plateTexture = null;
    this.roomUniforms.uPlate.value = this.blank;
    this.roomUniforms.uHasPlate.value = 0;
    this.hasRoom = false;
    this.roomStale = true;
  }

  /** How far their camera looks up at them (radians, from their face tracker): stands them upright. */
  setFaceTilt(tilt) {
    this.faceTilt = Number.isFinite(tilt) ? Math.max(-MAX_TILT, Math.min(MAX_TILT, tilt)) : null;
  }

  /** Where the upright correction comes from: 'face' or 'none'. */
  get tiltSource() {
    return this.faceTilt !== null ? 'face' : 'none';
  }

  /** Light and shade on them: a key of SHADING. */
  setShading(name) {
    const [amount, glow] = SHADING[name] ?? SHADING.subtle;
    this.shading.value.set(amount, glow);
  }

  /** How out of focus their room is: a key of ROOM_FOCUS. */
  setRoomFocus(focus) {
    if (ROOM_FOCUS[focus] !== undefined) this.focus = focus;
    this.roomStale = true;
  }

  setDetail(detail) {
    if (LAYER_DETAIL[detail]) this.detail = detail;
    this.gridWidth = 0; // rebuilt on the next update
  }

  /** What's beyond their room (and the page's background). */
  setBackdrop(color) {
    // The shaders write colors as they come (like the video), so hand them the sRGB values.
    const srgb = color.getRGB({ r: 0, g: 0, b: 0 }, THREE.SRGBColorSpace);
    this.roomUniforms.uBackdrop.value.set(srgb.r, srgb.g, srgb.b);
  }

  /** The size of the color picture in the packed video, or null until frames arrive. */
  get pictureSize() {
    const video = this.video;
    if (!video?.videoWidth || video.readyState < 2) return null;
    return { width: Math.round((video.videoWidth * 2) / 3), height: video.videoHeight };
  }

  #build(gridWidth, gridHeight) {
    this.gridWidth = gridWidth;
    this.gridHeight = gridHeight;
    this.fields?.forEach((target) => target.dispose());
    this.fields = [new THREE.WebGLRenderTarget(gridWidth, gridHeight, fieldOptions), new THREE.WebGLRenderTarget(gridWidth, gridHeight, fieldOptions)];
    this.firstFrame = true;
    this.newFrame = true;

    for (const old of [this.person, this.personSoft]) {
      if (!old) continue;
      this.remove(old);
      old.geometry.dispose();
    }
    const geometry = gridGeometry(gridWidth, gridHeight);
    this.person = new THREE.Mesh(geometry, this.solidMaterial);
    this.personSoft = new THREE.Mesh(geometry, this.softMaterial);
    this.person.renderOrder = 1;
    this.personSoft.renderOrder = 2;
    for (const mesh of [this.person, this.personSoft]) {
      mesh.frustumCulled = false;
      this.add(mesh);
    }
    this.fieldUniforms.uSmooth.value.set(1.5 / gridWidth, 1.5 / gridHeight);
    const span = 1 + 2 * PERSON_EDGE;
    for (const material of [this.solidMaterial, this.softMaterial]) material.uniforms.uCell.value.set(span / gridWidth, span / gridHeight);
  }

  /**
   * Call once per frame, before rendering the scene.
   * @param {THREE.WebGLRenderer} renderer
   * @param {{ P:number, tanX:number, tanY:number }} view  from homeView() in viewGeometry.js
   * @param {{ relief:number, wall:number, pop:number, mirror:boolean, tiltOffset:number }} look
   */
  update(renderer, view, look) {
    const picture = this.pictureSize;
    if (!picture) {
      this.visible = false;
      return;
    }
    const aspect = picture.width / picture.height;
    const long = LAYER_DETAIL[this.detail];
    const gridWidth = aspect >= 1 ? long : Math.round(long * aspect);
    const gridHeight = aspect >= 1 ? Math.round(long / aspect) : long;
    if (gridWidth !== this.gridWidth || gridHeight !== this.gridHeight) this.#build(gridWidth, gridHeight);

    this.fieldUniforms.uTexel.value.set(1 / this.video.videoWidth, 1 / this.video.videoHeight);
    const refreshed = this.newFrame || this.alwaysRefresh;
    if (refreshed) {
      this.newFrame = false;
      const [previous, next] = this.fields;
      this.fieldUniforms.uPrevious.value = previous.texture;
      this.fieldUniforms.uFirst.value = this.firstFrame ? 1 : 0;
      const before = renderer.getRenderTarget();
      renderer.setRenderTarget(next);
      renderer.render(this.fieldScene, this.passCamera);
      renderer.setRenderTarget(before);
      this.fields = [next, previous];
      this.firstFrame = false;
    }
    this.field.value = this.fields[0].texture;
    if (refreshed || this.roomStale) this.#renderRoom(renderer, picture);

    this.tilt = (this.faceTilt ?? 0) + (look.tiltOffset || 0);
    this.view.value.set(view.tanX, view.tanY, view.P, look.mirror ? -1 : 1);
    this.look.value.set(look.relief, Math.max(1.1, look.wall), look.pop, this.tilt);
    this.roomUniforms.uReach.value.set(PERSON_REACH, PERSON_REACH * aspect);
    this.visible = true;
  }

  /**
   * The room as a flat picture, redrawn when a new frame (or room plate, or focus) comes in: a small
   * copy with mipmaps (past its edges, it's drawn from that, out of focus), and the out-of-focus room.
   */
  #renderRoom(renderer, picture) {
    this.roomStale = false;
    const edgeHeight = Math.max(2, Math.round((EDGE_WIDTH * picture.height) / picture.width));
    if (!this.edgeTarget || this.edgeTarget.height !== edgeHeight) {
      this.edgeTarget?.dispose();
      this.edgeTarget = new THREE.WebGLRenderTarget(EDGE_WIDTH, edgeHeight, {
        minFilter: THREE.LinearMipmapLinearFilter,
        magFilter: THREE.LinearFilter,
        generateMipmaps: true, // (made after each render into it)
        depthBuffer: false,
      });
      this.roomUniforms.uEdgeSource.value = this.edgeTarget.texture;
      this.roomUniforms.uEdgeSize.value.set(EDGE_WIDTH, edgeHeight);
    }
    this.roomUniforms.uAspect.value = picture.width / picture.height;
    const before = renderer.getRenderTarget();
    renderer.setRenderTarget(this.edgeTarget);
    renderer.render(this.roomColorScene, this.passCamera);
    renderer.setRenderTarget(before);

    const sigma = ROOM_FOCUS[this.focus] ?? 0;
    this.roomUniforms.uBlurred.value = sigma > 0 ? 1 : 0;
    if (!(sigma > 0)) return;
    const width = Math.min(ROOM_PASS_WIDTH, picture.width);
    const height = Math.max(2, Math.round((width * picture.height) / picture.width));
    if (!this.roomTargets || this.roomTargets[0].width !== width || this.roomTargets[0].height !== height) {
      this.roomTargets?.forEach((target) => target.dispose());
      const options = { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false };
      this.roomTargets = [new THREE.WebGLRenderTarget(width, height, options), new THREE.WebGLRenderTarget(width, height, options)];
    }
    const [color, across] = this.roomTargets;
    // 25 taps cover ±3 standard deviations; space them out for wide blurs (the GPU's filtering fills in between).
    const sigmaTexels = sigma * width;
    const spacing = Math.max(1, (3 * sigmaTexels) / 12);
    this.blurUniforms.uSigma.value = sigmaTexels / spacing;
    renderer.setRenderTarget(color);
    renderer.render(this.roomColorScene, this.passCamera);
    this.blurUniforms.uSource.value = color.texture;
    this.blurUniforms.uStep.value.set(spacing / width, 0);
    renderer.setRenderTarget(across);
    renderer.render(this.blurScene, this.passCamera);
    this.blurUniforms.uSource.value = across.texture;
    this.blurUniforms.uStep.value.set(0, spacing / height);
    renderer.setRenderTarget(color);
    renderer.render(this.blurScene, this.passCamera);
    renderer.setRenderTarget(before);
    this.roomUniforms.uRoomBlurred.value = color.texture;
  }

  dispose() {
    this.roomTargets?.forEach((target) => target.dispose());
    this.edgeTarget?.dispose();
    this.roomColorScene.children[0].material.dispose();
    this.blurScene.children[0].material.dispose();
    this.texture?.dispose();
    this.fields?.forEach((target) => target.dispose());
    this.fieldScene.children[0].material.dispose();
    this.room.geometry.dispose();
    this.room.material.dispose();
    this.person?.geometry.dispose();
    this.plateTexture?.dispose();
    this.solidMaterial.dispose();
    this.softMaterial.dispose();
  }
}
