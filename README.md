# Holocall

**A video call you can look into.** Your webcam becomes live 3D on the other person's screen, standing in front of your own room, and they can look around you. It needs one ordinary camera per person: no depth sensor, no second camera, no headset. Everything runs in the browser.

> Working name, early prototype. **Move your head to look around the other person** (head-coupled viewing with [Holopane](https://github.com/AndyFreire/holopane): your screen acts as a window), or drag to orbit (scroll to zoom, right-drag to pan, double-click to reset).

## How it works

Two layers, like a 3D photo: **you**, live and rotoscoped, on a smooth 3D surface; and **your room**, an upright wall behind you. A single camera never sees the wall behind your head, so your side fills that part in, and everywhere the camera does see the room, it's your live video.

```
 YOUR SIDE                                                  THEIR SIDE
 ─────────                                                  ──────────
 webcam ─┬─► outline (MediaPipe Selfie Segmenter)
         │     snapped to the picture's edges (guided filter)
         ├─► face tracker (MediaPipe Face Landmarker, 478-point 3D mesh)
         │        ▼
         │   your shape: the face mesh, in a head, on a rounded body
         │        ▼
         │   [ color | shape / outline ]  one video frame ──WebRTC─► you, on a smooth
         │                                                             surface (Three.js)
         └─► room plate: the room with you removed,                   your room, an
             the part behind you filled in ──── data channel ──────► upright wall
                                                                       ──► orbit view
```

1. **The rotoscope.** Google's MediaPipe Selfie Segmenter finds your outline on a small copy of each frame ([`src/sender/segmenter.js`](src/sender/segmenter.js)). That model is made for heads and shoulders and only half sees a raised hand, so MediaPipe Hand Landmarker tracks your hands (21 points each) and each one is drawn in solid, palm and fingers ([`src/sender/handLocator.js`](src/sender/handLocator.js), [`handShape.js`](src/sender/handShape.js)). A guided filter pulls the outline onto the real edges in the picture (hair, ears, fingers, shoulders), smoothing the model's blocky edge, and it's steadied over time ([`src/sender/depthMath.js`](src/sender/depthMath.js)). It's sent as a soft edge: the last pixel or two fade out.
2. **Your shape.** No per-pixel depth guessing, which tears: a smooth surface instead ([`src/sender/faceShape.js`](src/sender/faceShape.js)).
   - *Face:* MediaPipe Face Landmarker tracks 478 points on your face with real 3D depth ([`src/sender/faceLocator.js`](src/sender/faceLocator.js)), and that mesh is drawn into the shape map exactly as measured, with its eye and mouth openings filled in: true human proportions, in your head's real pose.
   - *Your head:* a sculpted head-and-neck base mesh ([credits](#credits)), lined up once with MediaPipe's canonical face ([`scripts/fit-head.mjs`](scripts/fit-head.mjs)) and placed on your face every frame by the face tracker's rigid upper-face points (forehead, temples, nose, cheekbones, eye corners), so your skull, ears and neck follow your head's real pose and size ([`src/sender/headFit.js`](src/sender/headFit.js)). Its scalp is puffed out by your hair's thickness, measured from how far your outline reaches past the bare skull; past that (a big hairstyle), the surface carries on back from its edge.
   - *Your shoulders and chest:* a sculpted torso (from a bust base mesh, [credits](#credits): below the neck, extended down to the bottom of the picture) hanging from your head, turning only slowly and partly with it (you turn your head far more than your shoulders). It stays upright however your head usually tips (mostly your camera looking up at you), and a nod barely tips it. Past its outline (broader shoulders, your arms), the surface carries on back from its edge.
   - *Around your face, in real centimeters* (scaled by the spacing of your eyes): everything starts exactly at your face's edge: above it (forehead, temples) easing back into your skull, which never stands out in front of your face; under your chin turning steeply back to your neck. (Without a tracked face mesh, a head-sized ellipsoid and a neck column stand in for the model.) Without the torso model, your body sits behind your face (chest ~9 cm, its sides ~16 cm), round across its whole width. Where these meet, the nearest one is you, joined smoothly.
   - *Hands:* each tracked hand stands at its own distance, read from its size the way your eyes' spacing gives your face's (a hand raised toward the camera is in front of you), and your forearm eases back from it to your body.
   - *No face found:* a gently rounded "pillow" grown from your outline, so turning the view still shows a rounded form rather than a cardboard cutout.
   - *Never a spike:* the shape is kept within a person's depth range (from a hand at less than half your distance to the camera, to 1.6×; carried on a log scale), and carried a little past your outline so the soft edge always has a surface under it.
   - *Still, like a normal call:* the whole HD camera picture is sent as is, never cropped or panned.
3. **Color, shape and outline travel together.** Each outgoing frame is the camera picture with a side panel half its width: your shape on top (black where there's no person) and your outline below ([`src/shared/protocol.js`](src/shared/protocol.js)). One ordinary WebRTC video track carries both, and since each shape is paired with the exact frame it came from, they never drift apart ([`src/sender/sender.js`](src/sender/sender.js), [`depthWorker.js`](src/sender/depthWorker.js)).
4. **The room plate.** While you talk, your side learns what the room looks like wherever you're clearly not covering it (only pixels that stay room for several frames in a row, so you never leak into it as a ghost). Move around and it fills in for real: everything the camera has seen is kept as seen (so a picture frame behind your head continues), and kept in step with the camera's exposure as it drifts, so remembered patches match the live room. What was never seen is filled smoothly by default (a blurry continuation of what's around it; it never invents anything), or with AI texture from [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) on top of the smooth fill. The photo (~60 KB) goes over the call's data channel a moment after you join and every 6 seconds after that ([`src/sender/roomPlate.js`](src/sender/roomPlate.js), [`roomWorker.js`](src/sender/roomWorker.js)).
5. **Drawn as two meshes** ([`src/receiver/layers.js`](src/receiver/layers.js), math in [`viewGeometry.js`](src/receiver/viewGeometry.js)).
   - *You:* a dense mesh whose every vertex is pushed back along its camera ray by your shape, textured with the video at full resolution. The outline arrives as its own picture and is read as transparency, so the edge is soft and can never be mistaken for distance.
   - *Your room:* an upright wall square to the camera, colored from the live video wherever the camera sees it and from the room plate on and right around you. By default it's slightly out of focus, like a portrait lens, which makes you stand out and blends in the filled part. Past the edges of the camera's view, it carries on as its own reflection, more and more out of focus the farther out, then fades into the backdrop: more of the same room rather than a seam or stretched streaks.
   - *Upright:* laptop cameras look up at you. Your face tracker measures by how much (your head's tilt relative to the camera, averaged over a couple of seconds) and sends it along; both layers are turned upright together. The home view sits where your real camera was.
   - *From the home view you see exactly the normal video.* The 3D appears as you orbit.
6. **Look around them, with your head** ([`src/receiver/viewer.js`](src/receiver/viewer.js)). Head-coupled viewing with [Holopane](https://github.com/AndyFreire/holopane): your screen becomes a window onto them. The face tracker you already run for your own 3D says where your eyes are (the same camera picture, no second tracker), and Holopane steadies that, predicts it a little ahead to hide the camera's delay, takes where you sit as straight on, and builds the off-axis "window" projection. The glass sits at their face, so their face stays put while their room shifts behind them as you move. Only your view moves: your head never moves, turns or reshapes them. They always stand in front of their room, however close you set it (Settings → Room distance): near it, they ease in toward it rather than flatten against it, and the room never hides part of them. The view never shows past the edges of what their camera saw: where moving your head would, it zooms in just enough instead, and where their camera cut them off (the top of a head, the shoulders) they fade out softly. A soft light fixed in their space shades them as you look around (Settings → Shading; Hologram adds a cool glow at their edges), which shows their shape even straight on. You can also drag to orbit, scroll to zoom, right-drag to pan, double-click (or R) to go back to straight on. Looking at yourself, a window would cancel out (the you on screen moves with your head), so the view swings around you the opposite way instead, several times as far as you lean (up to about a third of a turn): lean a little to one side to see the side of your face (Settings → Head direction; Auto does this when it's you). Or press F to freeze yourself and look around the frozen you.

The call itself uses [PeerJS](https://peerjs.com): its free public server introduces the two browsers, then the video flows directly between them (or through PeerJS's relay on strict networks).

### Using a different head model

Any mesh of a whole head (and neck) will do: Y up, face toward +Z, any units; likewise a bust (head to chest) for the body. Put them in `assets/` and run

```bash
node scripts/fit-head.mjs assets/YourHead.obj assets/YourBust.obj
```

It lines each one up with the face tracker's canonical face (printing how closely it fits), marks the scalp (for hair), keeps the bust's shoulders and chest and extends them down, and rewrites [`src/sender/headModel.js`](src/sender/headModel.js). (The two base meshes Holocall uses aren't in this repository, only that fitted copy: see [`assets/README.md`](assets/README.md).)

## Run it

Requires Node.js 22+ and a recent browser (Chrome or Edge recommended).

```bash
npm install
npm run dev        # http://localhost:5174
npm test           # unit tests for the outline, shape, room and geometry math
```

- **Try it on yourself:** click *Try it on yourself* to see your own 3D stream, mirrored.
- **Call someone on the same Wi-Fi:** `npm run dev:lan`, open the `https://<your-ip>:5174` address it prints (accept the self-signed certificate warning), then *Start a call* and send the link. Until they open it you see yourself, like a video call before anyone joins (*Back* returns to the start); if they leave, the same link lets them call back.
- **Call anyone:** deploy to GitHub Pages (below) and share the link.

The first start downloads a few MB of models (outline and face tracker); the browser caches them. Choosing *AI texture* for the room fill downloads a 28 MB model once.

### Deploy to GitHub Pages

1. Run `npm install` once and commit `package-lock.json` (the workflow uses `npm ci`).
2. In the repo: Settings → Pages → Source: **GitHub Actions**.
3. Push to `main`. [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) builds and publishes the site.

## Controls

**Mute** (M) · **Reset view** (R, or double-click; also takes where you sit now as straight on) · **Freeze** (F, when trying it alone) · **My 3D** (S): see the color + shape you're sending · **Settings**:

| Setting | What it does |
| --- | --- |
| Head tracking | How much your head moves your view of them: Off, Subtle, Natural (default: the same angles as your real head movement) or Strong. |
| Head direction | Window: the view moves the way your head does (a call). Mirror: swings around them the opposite way, about three times as far as you lean, to see the sides of your own face. Auto (default): mirror when it's you. |
| Shading | Light and shade on them from a light fixed in their space: Off, Subtle (default) or Hologram (with a cool glow at their edges). |
| Depth | How much their face and body stand out (default 1×, true to life). 0 is flat video. |
| Room distance | How far behind them their room sits, in face-to-camera distances (default 2×). Nearer means less of what was hidden behind them shows when you look around them. |
| Tilt | Added to the tilt measured from their face, if they or the wall still lean. |
| Detail | How fine their 3D surface is: 320 / 480 / 640 vertices across. |
| Room focus | How out of focus their room is, like a portrait lens: Sharp, Soft (default) or Portrait. Softer makes them stand out and hides the filled-in part behind them. |
| Outline | How fine the outline you send is (working size 320 / 480 / 640 px across). |
| Room fill | How the part of your room behind you is filled in: Smooth (default) or AI texture. |
| Show performance | Frame rates and timings. |

Debug: `?fakedepth=1` replaces the camera models with a synthetic head-and-shoulders outline, for testing without them.

## Limitations

- **You're a front-facing shape.** Orbiting far to the side shows the edge of the shape (the back of your head isn't modeled); the view is limited to about ±30°.
- **The outline model can miss fast-moving hands**; those parts then sit on the wall when someone looks around you.
- **The room's photo is a still**, refreshed every 6 seconds; its colors are live wherever the camera sees it. The part behind you is a fill, not a recording.
- **Bandwidth:** about 3 Mbps per direction.
- **Strict corporate networks** may block the connection; there's no fallback beyond PeerJS's public relay yet.
- **Privacy:** video goes peer-to-peer, but the models and runtimes load from public CDNs (Google for the outline and face models, jsDelivr, Hugging Face for the optional fill model). Holopane's README shows how to self-host for a fully private build.

## Roadmap

- **Head-coupled view:** your head movement drives the view (Holopane), with the window behaving like real glass.
- **Hands:** add MediaPipe's hand tracker to the outline, so a waving hand is always part of you.
- **Better fill:** LaMa-class inpainting for busy backgrounds.
- **Unity client**, using Holopane's planned off-axis camera component.
- **Self-hosted models and a TURN server** for privacy and reliability.

## Credits

Also in the app: Settings → Credits (or *Credits* on the start screen).

**3D models**

- Head: [Male Head](https://sketchfab.com/3d-models/male-head-0247a25a04ba46b99629130277fe39b7) by [Alexander Antipov](https://sketchfab.com/Dessen), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: lined up with the face tracker, fitted to your face as you move, and its scalp puffed out for your hair.
- Shoulders and chest: [Male Base Head](https://sketchfab.com/3d-models/male-base-head-f7106b2aa16d493188cd73ae797aad52) by [ZEBandit3D](https://sketchfab.com/ZEBandit3D), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: only the part below the neck, made a little broader and deeper, and extended downward.
- Canonical face: [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google (Apache-2.0).

**Software and models**

- [Holopane](https://github.com/AndyFreire/holopane) (MIT): head-coupled perspective.
- [MediaPipe](https://ai.google.dev/edge/mediapipe) (Apache-2.0): Selfie Segmenter, Face Landmarker and Hand Landmarker.
- Guided filter: He, Sun & Tang, 2010.
- [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) by Picsart AI Research (MIT, code and weights): optional room fill texture.
- [ONNX Runtime Web](https://onnxruntime.ai) (MIT) · [Three.js](https://threejs.org) (MIT) · [PeerJS](https://peerjs.com) (MIT).

## License

MIT (see [LICENSE](LICENSE)), except the head and torso geometry in [`src/sender/headModel.js`](src/sender/headModel.js): it's adapted from the two models credited above and stays under their license, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
