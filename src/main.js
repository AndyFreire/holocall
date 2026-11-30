// Holocall: a two-person video call where each person appears to the other
// in 3D, in front of their own room. One ordinary camera per person:
//
//   your camera ─► outline (rotoscope) + face tracker's 3D mesh (sender.js)
//                  ─► [color | your shape over your outline] video ─► them
//               └► room plate (roomPlate.js): the room with you removed,
//                  the part behind you filled in
//                  ─ data channel, every few seconds ─► them
//   (the whole camera picture, never cropped or panned: like a normal call)
//
//   their video + room plate ─► two 3D layers (layers.js): them, live, on a
//                  smooth surface; and their room as an upright wall, colored
//                  from the live video except right behind them
//                  ─► a 3D view you can orbit with the mouse
//
// Head-coupled viewing (Holopane, viewer.js): your face tracker also says
// where your eyes are, and the view moves with your head as if your screen
// were a window onto them. Only your view moves; never them. Drag to orbit
// as well.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { DepthSender, OUTLINE_DETAIL } from './sender/sender.js';
import { FaceLocator } from './sender/faceLocator.js';
import { HandLocator } from './sender/handLocator.js';
import { PersonSegmenter } from './sender/segmenter.js';
import { RoomPlate } from './sender/roomPlate.js';
import { syntheticEyes, syntheticPersonMask } from './sender/depthMath.js';
import { LiveLayers, LAYER_DETAIL, ROOM_FOCUS, SHADING } from './receiver/layers.js';
import { HEAD_TRACKING, HeadCoupledView } from './receiver/viewer.js';
import { containFovDeg, FACE_DISTANCE_CM, homeView } from './receiver/viewGeometry.js';
import { CAMERA_FOV_DEG } from './shared/protocol.js';
import { Call } from './call/peer.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const FAKE_DEPTH = params.has('fakedepth'); // testing: a synthetic outline instead of the camera models

// ── Settings (remembered on this device) ──────────────────────────────────
const DEFAULTS = {
  depth: 1, // how much their face and body stand out, × true to life
  wall: 2, // how far behind them their room sits, in face-to-camera distances (nearer = less of what's behind them shows)
  tilt: 0, // degrees, added to the tilt measured from their face
  detail: 'balanced', // how fine their 3D surface is
  roomFocus: 'soft', // how out of focus their room is: sharp | soft | portrait
  headTracking: 'natural', // how much your head moves your view of them: off | subtle | natural | strong
  headDirection: 'auto', // window (a call) | mirror (looking at yourself) | auto: mirror when it's you
  shading: 'subtle', // light and shade on them: off | subtle | hologram
  quality: 'balanced', // how fine your outline is
  roomFill: 'smooth', // how the part of your room behind you is filled in: smooth | ai
  stats: false,
};
const STORAGE_KEY = 'holocall.settings.v10';
const settings = { ...DEFAULTS, ...loadSettings() };

function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
  } catch {
    return {};
  }
}
function saveSettings() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    /* private mode: settings just won't persist */
  }
}

// ── 3D view ───────────────────────────────────────────────────────────────
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
const BACKDROP = new THREE.Color(0x07090d);
renderer.setClearColor(BACKDROP);
document.body.prepend(renderer.domElement);
addEventListener('resize', () => renderer.setSize(innerWidth, innerHeight));

const scene = new THREE.Scene();
// Units are cm. Their eyes are at the origin; the home view looks at them from their camera's position.
const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 1, 5000);
camera.position.set(0, 0, FACE_DISTANCE_CM);
const layers = new LiveLayers({ detail: settings.detail, backdrop: BACKDROP, focus: settings.roomFocus });
layers.setShading(settings.shading);
scene.add(layers);

// What's drawn: the orbit camera's view, seen from where your eyes are (viewer.js).
const viewCamera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 1, 5000);
const viewer = new HeadCoupledView({ element: renderer.domElement, cameraFov: CAMERA_FOV_DEG });

// Orbit around their face. Limited angles: one camera only sees their front
// and a cone of their room, so the 3D holds up best near straight on.
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.rotateSpeed = 0.6;
controls.screenSpacePanning = true;
controls.minDistance = FACE_DISTANCE_CM * 0.3;
controls.maxDistance = FACE_DISTANCE_CM * 3;
controls.minAzimuthAngle = -0.55; // about ±31° left and right
controls.maxAzimuthAngle = 0.55;
controls.minPolarAngle = Math.PI / 2 - 0.4; // about ±23° up and down
controls.maxPolarAngle = Math.PI / 2 + 0.4;
controls.update();
controls.saveState(); // the home view, for reset()
renderer.domElement.addEventListener('dblclick', resetView);
let viewMoved = false; // has the person dragged away from the home view?
controls.addEventListener('start', () => (viewMoved = true));

function resetView() {
  controls.reset();
  viewMoved = false;
  viewer.recenter();
}

// The home view sits where their real camera was: usually a little below
// their face, looking up (their face tracker tells us how much).
let homeTilt = 0;
function updateHome(tilt) {
  if (Math.abs(tilt - homeTilt) < 0.002) return;
  homeTilt = tilt;
  controls.position0.set(0, -Math.sin(tilt) * FACE_DISTANCE_CM, Math.cos(tilt) * FACE_DISTANCE_CM);
  controls.target0.set(0, 0, 0);
  if (!viewMoved) {
    camera.position.copy(controls.position0);
    controls.target.set(0, 0, 0);
  }
}

const selfVideo = $('self');
const remoteVideo = $('remote');
const remoteAudio = $('remote-audio');

let mode = null; // 'host' | 'guest' | 'solo'
let sender = null;
let call = null;
let cameraStream = null;
let micStream = null;
let faces = null;
let hands = null; // the hand tracker, once loaded (it doesn't hold up the start)
let room = null;
let latestPlate = null;
let inviteUrl = '';
let lastView = null;
let showingSelf = false; // the 3D view shows you: trying it on yourself, or waiting for the other person to join
let theirRoom = null; // their latest room plate and tilt, kept until their video replaces yours on screen
let theirTilt = null;

// ── Screens ───────────────────────────────────────────────────────────────
const panels = ['lobby', 'invited', 'status'];
function showPanel(id) {
  for (const panel of panels) $(panel).hidden = panel !== id;
}

function setStatus(text, { progress = null, restart = false, back = !restart } = {}) {
  showPanel('status');
  $('waiting').hidden = true;
  $('status-text').textContent = text;
  $('progress').hidden = progress === null;
  if (progress !== null) $('progress').firstElementChild.style.width = `${Math.round(progress * 100)}%`;
  $('restart').hidden = !restart;
  $('back').hidden = !back;
}

let toastTimer = 0;
function toast(text, ms = 5000) {
  const element = $('toast');
  element.textContent = text;
  element.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (element.hidden = true), ms);
}

function fail(error) {
  console.error('[holocall]', error);
  if (call) call.onEnded = null;
  sender?.stop();
  call?.hangUp();
  setStatus(error?.message || String(error), { restart: true });
  $('controls').hidden = true;
}

const isInAppBrowser = /FBAN|FBAV|FB_IAB|Instagram|LinkedInApp|Line\/|MicroMessenger|Snapchat|TikTok|Twitter/i.test(navigator.userAgent);
const code = params.get('join');
if (isInAppBrowser) {
  setStatus('This app can’t use the camera inside another app’s browser. Open the link in Chrome, Edge or Safari.', { back: false });
} else if (code) {
  showPanel('invited');
} else {
  showPanel('lobby');
}

// ── Starting your side: camera, microphone, outline, face tracker ─────────
function describeCameraError(error) {
  switch (error?.name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return 'Camera access was blocked. Click the camera icon in the address bar, allow the camera, then reload.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No camera was found on this device.';
    case 'NotReadableError':
    case 'TrackStartError':
      return 'The camera is busy. Close other apps or tabs that are using it (video calls, other camera pages), then reload.';
    default:
      if (!window.isSecureContext) return 'The camera only works on secure (https://) pages. Open the https:// link instead.';
      return `The camera couldn't start (${error?.name || 'unknown error'}: ${error?.message || 'no details'}).`;
  }
}

async function startLocal() {
  setStatus('Starting your camera…');
  try {
    // HD: a sharper picture for the other person.
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
      audio: false,
    });
  } catch (error) {
    throw new Error(describeCameraError(error));
  }
  selfVideo.srcObject = cameraStream;
  await selfVideo.play().catch(() => {});
  selfVideo.hidden = false;

  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: false,
    });
  } catch (error) {
    console.warn('[holocall] no microphone', error);
    toast('No microphone access: the other person won’t hear you.');
  }

  // The outline model and the face tracker (both small, from Google's MediaPipe).
  setStatus('Loading the outline and face models…');
  const optional = (promise, what) =>
    promise.catch((error) => {
      console.warn(`[holocall] ${what} unavailable`, error);
      return null;
    });
  const facesReady = optional(FaceLocator.create(), 'face tracker (your face shape and tilt)');
  if (!FAKE_DEPTH) optional(HandLocator.create(), 'hand tracker (solid hands)').then((tracker) => (hands = tracker));
  const segmenterReady = FAKE_DEPTH
    ? Promise.resolve({ segment: (image) => syntheticPersonMask(image.width, image.height, performance.now() / 1000) })
    : optional(PersonSegmenter.create(), 'outline model');

  sender = new DepthSender({
    video: selfVideo,
    quality: settings.quality,
    fake: FAKE_DEPTH,
    locateFace: () => {
      const face = faces?.locate(selfVideo) ?? null;
      viewer.push(face, selfVideo.videoWidth, selfVideo.videoHeight); // your eyes also move your view
      return face ?? (FAKE_DEPTH ? syntheticEyes(performance.now() / 1000) : null);
    },
    locateHands: () => hands?.locate(selfVideo) ?? [],
  });
  sender.onError = (error) => fail(new Error(`The 3D stopped working: ${error.message}`));
  await sender.load();
  [faces, sender.segmenter] = await Promise.all([facesReady, segmenterReady]);
  if (!sender.segmenter) toast('The outline model couldn’t load: you’ll be sent as flat video.', 8000);

  // Your room travels separately as a still, with the part behind you filled in.
  if (sender.segmenter) {
    room = new RoomPlate({ fill: settings.roomFill, onPlate: shareRoom });
    room.load();
    sender.onCapture = (picture, mask, width, height, epoch) => room.observe(picture, mask, width, height, epoch);
  }
  sender.start();
  $('sending-preview').append(sender.canvas);

  return new MediaStream([...sender.stream.getVideoTracks(), ...(micStream?.getAudioTracks() ?? [])]);
}

// How far your camera looks up at you (from your face tracker), shared once a second so the
// other side can stand you upright.
setInterval(() => {
  const tilt = faces?.tilt;
  if (tilt === null || tilt === undefined) return;
  if (showingSelf) layers.setFaceTilt(tilt);
  call?.sendPose({ tilt });
}, 1000);

const showRoom = (plate) => layers.setRoom(plate).catch((error) => console.warn('[holocall] bad room plate', error));

/** A new room plate of yours: send it to the other person (and show it to yourself while you're on screen). */
function shareRoom(plate) {
  latestPlate = plate;
  if (showingSelf) showRoom(plate);
  call?.sendRoom(plate);
}

function wireCall() {
  call.onRemoteStream = showThem;
  // (Their room and tilt can come in before their video does: kept until it replaces you on screen.)
  call.onRoom = (plate) => {
    theirRoom = plate;
    if (!showingSelf) showRoom(plate);
  };
  call.onPose = (pose) => {
    theirTilt = pose.tilt;
    if (!showingSelf) layers.setFaceTilt(pose.tilt);
  };
  if (latestPlate) call.sendRoom(latestPlate);
  call.onEnded = () => {
    theirRoom = null;
    theirTilt = null;
    remoteAudio.srcObject = null;
    if (mode === 'host') {
      // Back to waiting: the same link lets them (or someone else) call back.
      waitForThem('They left the call. The same link still works: send it again to call back.');
      toast('The call ended.');
      return;
    }
    $('controls').hidden = true;
    remoteVideo.srcObject = null;
    layers.visible = false;
    setStatus('The call ended.', { restart: true });
  };
  call.onError = (error) => toast(error.message, 8000);
}

async function host() {
  mode = 'host';
  const localStream = await startLocal();
  call = new Call(localStream);
  wireCall();
  setStatus('Opening a room…');
  const roomCode = await call.host();
  const url = new URL(location.href);
  url.search = '';
  url.searchParams.set('join', roomCode);
  if (FAKE_DEPTH) url.searchParams.set('fakedepth', '1');
  inviteUrl = url.href;
  $('invite-url').value = inviteUrl;
  $('show-invite').hidden = false;
  waitForThem('Waiting for them to join. Send them this link: the call starts when they open it. Meanwhile, this is you in 3D (mirrored).');
}

async function join() {
  mode = 'guest';
  const localStream = await startLocal();
  call = new Call(localStream);
  wireCall();
  waitForThem('Connecting to the call…');
  await call.join(code);
}

async function solo() {
  mode = 'solo';
  await startLocal();
  showStream(sender.stream, { self: true }); // your own outgoing stream, shown back to you (mirrored)
  $('freeze').hidden = false;
  toast('This is you in 3D, as the other person would see you (mirrored). Lean to one side to see the side of your face, or drag to look around. F freezes you.', 10000);
}

/** Until the other person is here: you, in 3D, like a video call before anyone joins. */
function waitForThem(text) {
  showStream(sender.stream, { self: true });
  layers.clearRoom();
  if (latestPlate) showRoom(latestPlate);
  layers.setFaceTilt(faces?.tilt ?? null);
  $('waiting-text').textContent = text;
  $('invite').hidden = mode !== 'host';
  $('waiting').hidden = false;
  resetView();
}

/** They're here: their video replaces yours. */
function showThem(stream) {
  showStream(stream, { self: false });
  $('waiting').hidden = true;
  layers.clearRoom();
  if (theirRoom) showRoom(theirRoom);
  layers.setFaceTilt(theirTilt);
  resetView();
  toast('You’re connected. Move your head, or drag, to look around them.');
}

/** Show this packed stream (color + shape + outline) in the 3D view: yours, or theirs. */
function showStream(stream, { self }) {
  showingSelf = self;
  remoteVideo.srcObject = stream;
  remoteVideo.play().catch(() => {});
  if (self) {
    remoteAudio.srcObject = null;
  } else {
    remoteAudio.srcObject = stream; // plays the audio tracks (tracks added later are picked up too)
    remoteAudio.play().catch(() => toast('Click anywhere to hear the other person.'));
  }
  layers.setVideo(remoteVideo);
  for (const panel of panels) $(panel).hidden = true;
  $('controls').hidden = false;
  waitingSince = performance.now();
}

/** Stop everything and go back to the start (or, invited, to the invitation). */
function goHome({ keepInvite = false } = {}) {
  if (call) call.onEnded = null;
  call?.hangUp();
  sender?.stop();
  room?.stop();
  for (const stream of [cameraStream, micStream]) stream?.getTracks().forEach((track) => track.stop());
  location.href = location.pathname + (keepInvite ? location.search : '');
}

// ── Buttons ───────────────────────────────────────────────────────────────
const run = (task) => () => task().catch(fail);
$('host').onclick = run(host);
$('solo').onclick = run(solo);
$('join').onclick = run(join);
$('restart').onclick = () => goHome();
$('back').onclick = () => goHome({ keepInvite: true });
$('waiting-back').onclick = () => goHome({ keepInvite: true });
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(inviteUrl);
    $('copy').textContent = 'Copied';
    setTimeout(() => ($('copy').textContent = 'Copy link'), 1800);
  } catch {
    $('invite-url').select();
  }
};
$('show-invite').onclick = async () => {
  try {
    await navigator.clipboard.writeText(inviteUrl);
    toast('Invite link copied.');
  } catch {
    toast(inviteUrl, 10000);
  }
};

function toggleMic() {
  const track = micStream?.getAudioTracks()[0];
  if (!track) return toast('No microphone.');
  track.enabled = !track.enabled;
  $('mic').setAttribute('aria-pressed', String(!track.enabled));
  $('mic').textContent = track.enabled ? 'Mute' : 'Unmute';
}
/** Hold the picture still (handy alone: your head then only moves your view, not the you on screen). */
function toggleFreeze() {
  if (!remoteVideo.srcObject) return;
  if (remoteVideo.paused) remoteVideo.play().catch(() => {});
  else remoteVideo.pause();
  $('freeze').setAttribute('aria-pressed', String(remoteVideo.paused));
  $('freeze').textContent = remoteVideo.paused ? 'Unfreeze' : 'Freeze';
}
function toggleSending() {
  const preview = $('sending-preview');
  preview.hidden = !preview.hidden;
  $('sending').setAttribute('aria-pressed', String(!preview.hidden));
}
$('mic').onclick = toggleMic;
$('reset-view').onclick = resetView;
$('sending').onclick = toggleSending;
$('freeze').onclick = toggleFreeze;
$('open-settings').onclick = () => {
  const panel = $('settings');
  panel.hidden = !panel.hidden;
  $('open-settings').setAttribute('aria-pressed', String(!panel.hidden));
};
$('leave').onclick = () => goHome();

// ── Credits ───────────────────────────────────────────────────────────────
let hiddenForCredits = []; // the screens the credits are covering, to bring back on close
function openCredits() {
  if (!$('credits').hidden) return;
  hiddenForCredits = panels.filter((id) => !$(id).hidden);
  for (const id of hiddenForCredits) $(id).hidden = true;
  $('credits').hidden = false;
}
function closeCredits() {
  $('credits').hidden = true;
  for (const id of hiddenForCredits) $(id).hidden = false;
  hiddenForCredits = [];
}
$('lobby-credits').onclick = openCredits;
$('open-credits').onclick = openCredits;
$('close-credits').onclick = closeCredits;

addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !$('credits').hidden) return closeCredits();
  if (event.target.closest?.('input, select') || event.metaKey || event.ctrlKey) return;
  if ($('controls').hidden) return;
  const key = event.key.toLowerCase();
  if (key === 'm') toggleMic();
  else if (key === 'r') resetView();
  else if (key === 's') toggleSending();
  else if (key === 'f' && !$('freeze').hidden) toggleFreeze();
});

// The waiting card sits just above the controls, however many rows they wrap onto.
new ResizeObserver(() => document.documentElement.style.setProperty('--controls-height', `${$('controls').offsetHeight}px`)).observe($('controls'));

// Fade the controls out when the mouse is still, so the picture is uncluttered.
let idleTimer = 0;
function wake() {
  $('controls').classList.remove('idle');
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => $('controls').classList.add('idle'), 3500);
}
addEventListener('pointermove', wake);
addEventListener('pointerdown', () => {
  wake();
  if (remoteAudio.srcObject && remoteAudio.paused) remoteAudio.play().catch(() => {});
});

// ── Settings panel ────────────────────────────────────────────────────────
const sliders = {
  depth: (v) => `${v.toFixed(2)}×`,
  wall: (v) => `${v.toFixed(1)}×`,
  tilt: (v) => `${v > 0 ? '+' : ''}${v.toFixed(0)}°`,
};
const choices = {
  detail: { values: LAYER_DETAIL, apply: (value) => layers.setDetail(value) },
  'room-focus': { key: 'roomFocus', values: ROOM_FOCUS, apply: (value) => layers.setRoomFocus(value) },
  'head-tracking': { key: 'headTracking', values: HEAD_TRACKING, apply: () => viewer.recenter() },
  'head-direction': { key: 'headDirection', values: { auto: 1, window: 1, mirror: 1 }, apply: () => viewer.recenter() },
  shading: { values: SHADING, apply: (value) => layers.setShading(value) },
  quality: { values: OUTLINE_DETAIL, apply: (value) => sender?.setQuality(value) },
  'room-fill': { key: 'roomFill', values: { smooth: 1, ai: 1 }, apply: (value) => room?.setFill(value) },
};
function syncSettingsUi() {
  for (const [key, format] of Object.entries(sliders)) {
    const input = $(key);
    input.value = settings[key];
    input.nextElementSibling.textContent = format(Number(settings[key]));
  }
  for (const [id, choice] of Object.entries(choices)) $(id).value = settings[choice.key ?? id];
  $('stats-toggle').checked = settings.stats;
  $('stats').hidden = !settings.stats;
}
for (const [key, format] of Object.entries(sliders)) {
  $(key).addEventListener('input', (event) => {
    settings[key] = Number(event.target.value);
    event.target.nextElementSibling.textContent = format(settings[key]);
    saveSettings();
  });
}
for (const [id, choice] of Object.entries(choices)) {
  $(id).onchange = (event) => {
    const key = choice.key ?? id;
    settings[key] = event.target.value in choice.values ? event.target.value : DEFAULTS[key];
    choice.apply(settings[key]);
    saveSettings();
  };
}
$('stats-toggle').onchange = (event) => {
  settings.stats = event.target.checked;
  $('stats').hidden = !settings.stats;
  saveSettings();
};
$('reset-settings').onclick = () => {
  Object.assign(settings, DEFAULTS);
  for (const [id, choice] of Object.entries(choices)) choice.apply(settings[choice.key ?? id]);
  saveSettings();
  syncSettingsUi();
};
syncSettingsUi();

/** How their 3D should look right now, from the settings (see viewGeometry.js). */
function currentLook() {
  const P = lastView?.P ?? FACE_DISTANCE_CM;
  return {
    relief: settings.depth * (lastView?.lifeSizeCm ?? P),
    wall: settings.wall,
    pop: 0.3 * P,
    mirror: showingSelf,
    tiltOffset: (settings.tilt * Math.PI) / 180,
  };
}

// ── Every frame ───────────────────────────────────────────────────────────
let waitingSince = 0;
let frames = 0;
let fps = 0;
let fpsStarted = performance.now();
let backdropTint = null;

renderer.setAnimationLoop(() => {
  const picture = layers.pictureSize;
  if (picture) {
    lastView = homeView(picture.width / picture.height, CAMERA_FOV_DEG);
    // At home, their whole picture shows, like a normal video call.
    const aspect = renderer.domElement.clientWidth / renderer.domElement.clientHeight;
    const fov = containFovDeg(lastView, aspect);
    if (camera.aspect !== aspect || Math.abs(camera.fov - fov) > 1e-3) {
      camera.aspect = aspect;
      camera.fov = fov;
      camera.updateProjectionMatrix();
    }
    layers.update(renderer, lastView, currentLook());
    updateHome(layers.tilt ?? 0);
    // Beyond the edges of their room: a darker shade of the room itself.
    if (layers.roomTint && backdropTint !== layers.roomTint) {
      backdropTint = layers.roomTint;
      const tint = BACKDROP.clone().lerp(layers.roomTint, 0.6);
      renderer.setClearColor(tint);
      layers.setBackdrop(tint);
    }
    waitingSince = 0;
  } else if (waitingSince && performance.now() - waitingSince > 2500 && $('toast').hidden) {
    toast('Waiting for their video…', 2500);
  }

  controls.update();
  viewer.apply(camera, controls.target, viewCamera, {
    strength: HEAD_TRACKING[settings.headTracking] ?? 1,
    mirror: settings.headDirection === 'mirror' || (settings.headDirection === 'auto' && showingSelf),
    picture: viewMoved ? null : lastView, // at home, keep within their picture; once you orbit, it's up to you
  });
  renderer.render(scene, viewCamera);

  frames++;
  const now = performance.now();
  if (now - fpsStarted >= 1000) {
    fps = Math.round((frames * 1000) / (now - fpsStarted));
    frames = 0;
    fpsStarted = now;
    if (settings.stats) updateStats();
  }
});

function updateStats() {
  const e = viewer.eye;
  const lines = [
    `view       ${fps} fps · head tracking: ${settings.headTracking}${settings.headTracking !== 'off' ? ` (${viewer.source}: ${e.x.toFixed(1)}, ${e.y.toFixed(1)}, ${e.z.toFixed(1)} cm${viewer.zoom < 0.999 ? ` · zoom ${(1 / viewer.zoom).toFixed(2)}×` : ''})` : ''}`,
  ];
  if (sender) {
    const s = sender.stats;
    lines.push(`you → 3D   ${s.fps} fps · ${s.ms.toFixed(0)} ms · outline ${s.width}×${s.height}: ${s.outline ? 'on' : 'off'}`);
    lines.push(
      `           face shape: ${s.faced ? 'mesh' : 'body only'} · hands: ${hands ? s.hands : '…'} · your tilt ${faces?.tilt != null ? `${((faces.tilt * 180) / Math.PI).toFixed(1)}°` : '…'} · camera ${selfVideo.videoWidth}×${selfVideo.videoHeight}`,
    );
  }
  if (room) {
    lines.push(
      `your room  ${room.version ? `plate ${room.version} · ${room.lastMs.toFixed(0)} ms` : 'learning…'} · ${Math.round(room.seenFraction * 100)}% seen · fill: ${room.filling || '…'}`,
    );
  }
  if (layers.visible) {
    const p = layers.pictureSize;
    lines.push(
      `them       ${p.width}×${p.height} picture · room: ${layers.hasRoom ? 'yes' : 'not yet'} · upright ${((layers.tilt * 180) / Math.PI).toFixed(1)}° (from ${layers.tiltSource})`,
    );
  }
  $('stats').textContent = lines.join('\n');
}

// For poking at things from the console while developing.
Object.assign(window, {
  holocall: { camera, viewCamera, viewer, controls, layers, settings, get sender() { return sender; }, get call() { return call; }, get faces() { return faces; }, get hands() { return hands; }, get room() { return room; } },
});
