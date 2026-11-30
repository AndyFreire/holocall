// What travels between the two ends of a call.
//
// Each video frame the sender transmits is the camera picture with a side
// panel half its width, holding two gray pictures at a quarter of its size:
//
//   ┌──────────────────┬─────────┐
//   │                  │  shape  │
//   │   color (RGB)    ├─────────┤
//   │                  │ outline │
//   └──────────────────┴─────────┘
//
// Packing them into ONE video track keeps them in lockstep: the shape and
// outline were computed from exactly the picture beside them, so the 3D never
// drifts from the colors when someone moves. Any normal WebRTC connection can
// carry it, with no custom codec.
//
//   - shape: relative distance (1 = their eyes) on a log scale (encodeDistance
//     below), from a hand held close (bright) to the far edges of their body
//     (dark); black where there's no person.
//     It's carried a little past the outline, so the soft edge always has a
//     shape under it.
//   - outline: the rotoscope matte, the person's opacity (white = person).
//
// The room behind them arrives separately as a still "room plate" (a photo
// of the room with the person removed and the part behind them filled in),
// sent over the call's data channel every few seconds, plus how far their
// camera looks up at them ({ type: 'pose', tilt }) about once a second.

/**
 * The range of relative distances the shape picture carries (1 = their eyes): from a hand held
 * at less than half their eyes' distance to the far edges of their body. Gray levels: FLOOR at
 * the farthest, 1 at the nearest, evenly spread on a log scale (equal steps are equal
 * percentages of distance: about 3 mm at their face).
 */
export const DISTANCE_RANGE = { nearest: 0.4, farthest: 1.6, floor: 0.15 };
const LOG_SPAN = Math.log(DISTANCE_RANGE.farthest / DISTANCE_RANGE.nearest);

/** Relative distance → gray level (0..1). */
export function encodeDistance(s) {
  const { nearest, farthest, floor } = DISTANCE_RANGE;
  const clamped = Math.min(farthest, Math.max(nearest, s));
  return floor + ((1 - floor) * Math.log(farthest / clamped)) / LOG_SPAN;
}

/** Gray level (0..1) → relative distance. */
export function decodeDistance(encoded) {
  const { farthest, floor } = DISTANCE_RANGE;
  return farthest * Math.exp(-((encoded - floor) / (1 - floor)) * LOG_SPAN);
}

/** The same, for shaders. */
export const DECODE_DISTANCE_GLSL = /* glsl */ `
  float decodeDistance(float encoded) {
    return ${DISTANCE_RANGE.farthest.toFixed(4)} * exp(-((encoded - ${DISTANCE_RANGE.floor.toFixed(4)}) / ${(1 - DISTANCE_RANGE.floor).toFixed(4)}) * ${LOG_SPAN.toFixed(6)});
  }
`;

/** Gray level (0..1) their eyes are encoded at. */
export const ENCODED_FACE = encodeDistance(1);

/** Below this gray level the shape picture means "no person here". */
export const PERSON_MIN_ENCODED = 0.12;

/**
 * Assumed field of view of the sender's webcam, in degrees, across its long
 * side. Same assumption Holopane makes for face tracking (most laptop and
 * phone front cameras are 60–75°).
 */
export const CAMERA_FOV_DEG = 65;
