# Holocall

A 3D video call that runs in your browser, using the webcam already on your laptop. The other person shows up in 3D, standing in front of their own room, and when you move your head the view moves with you, as if your screen were a window.

**[Try the demo](https://andyfreire.github.io/holocall/)**

It works best in Chrome or Edge on a laptop or desktop. *Try it on yourself* works without a second person.

## Why I built this

Google's [Project Starline](https://blog.google/technology/research/project-starline-google-beam-update/) (now Google Beam) is one of the most impressive things I've seen in video calling. It makes the person on the other end look like they're sitting across the table from you, with custom cameras, a light field display and years of research behind it.

I kept wondering how much of that feeling you could get with what's already on a laptop: one ordinary webcam and AI models running in the browser. Holocall is my attempt to find out. It's a personal experiment and nowhere near what the Starline team built, but it gets surprisingly far with one camera.

## How it works

```
 SENDER                                                      VIEWER
 webcam ─► AI segmentation + face tracking ─► 3D shape ─┐
                                                        ├─ WebRTC ─► the sender on a 3D mesh,
 webcam ─► background rotoscope + inpainting ─► room ───┘            in front of their room
                                                                          ▲
                                         viewer's webcam ─► eye tracking ─┘ moves the view
```

### The person on camera

An AI segmentation model (MediaPipe Selfie Segmenter) cuts you out of the background on every frame. It tends to miss raised hands, so a hand tracker fills those in, and a guided filter snaps the edge to real detail like hair and ears.

To give you depth, a face tracker (MediaPipe Face Landmarker) finds 478 points on your face in 3D. A sculpted head model and a torso model are fitted to those points every frame, which gives a depth map of your face, head and shoulders. On the viewer's side, your video is projected onto a dense 3D mesh shaped by that depth map.

I tried Gaussian splatting first, but at webcam resolution and in real time it came out too low resolution to look like a person, so I switched to the mesh.

Each video frame carries your picture with the depth map and outline packed beside it, so the shape always lines up with the picture.

### The room behind them

While you talk, your side runs a background rotoscope: it builds a picture of your room from every part it has seen without you in front of it, and fills in more as you move around. The part you've always been blocking gets inpainted. By default that's a smooth fill, and you can switch on AI inpainting ([MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN)) under Settings → Room fill.

That background plate is sent every few seconds and drawn as a wall behind you, so when the viewer looks around you they see your room instead of a hole.

### The person watching

The viewer's own webcam tracks where their eyes are. As their head moves, the virtual camera moves with it and the scene is redrawn with the perspective you'd get looking through a window. This is head-coupled perspective, and it uses my library [Holopane](https://github.com/AndyFreire/holopane). The person on the other end stays at the glass while their room shifts behind them, which is what makes a flat screen read as 3D.

It only works for one viewer at a time. The view is worked out for one pair of eyes, so someone watching over your shoulder sees it slightly off.

In *Try it on yourself*, the view swings the opposite way, like a mirror, so leaning to one side shows the side of your own face. You can also press F to freeze yourself and look around.

The call is set up through [PeerJS](https://peerjs.com). After that, the video goes directly between the two browsers, or through PeerJS's relay on networks that block direct connections.

## Try it

Open the **[demo](https://andyfreire.github.io/holocall/)** and pick *Try it on yourself* or *Start a call*. To call someone, send them the link it gives you. You'll see yourself until they join.

To run it locally you need Node.js 22 or newer:

```bash
npm install
npm run dev        # http://localhost:5174
npm test           # unit tests
```

A `localhost` link only works on your own computer. To call someone on the same Wi-Fi, run `npm run dev:lan` and use the `https://<your-ip>:5174` address it prints (you'll need to accept a certificate warning). For calls over the internet, use the demo site.

The first visit downloads a few MB of models, which the browser then caches. AI inpainting downloads another 28 MB the first time you turn it on.

## Controls

Move your head to look around the other person, or drag to orbit. Scroll to zoom, right-drag to pan, and double-click (or press R) to go back to the straight-on view.

Keys: **M** mute · **R** reset view · **S** show what you're sending (color and depth) · **F** freeze (when trying it on yourself)

| Setting | What it does |
| --- | --- |
| Head tracking | How much your head moves the view: Off, Subtle, Natural (default) or Strong. |
| Head direction | Window moves the view the way your head moves, for calls. Mirror swings it the opposite way, for looking at yourself. Auto (default) picks for you. |
| Depth | How much the other person stands out. 1× is life size, 0 is flat video. |
| Room distance | How far behind them their room sits. Closer means less of the filled-in part shows. |
| Tilt | A correction if they or their wall still look tilted. |
| Detail | How fine their 3D mesh is. |
| Shading | Lighting on them that moves as you look around: Off, Subtle (default) or Hologram, which adds a glow at the edges. |
| Room focus | How blurred their room is: Sharp, Soft (default) or Portrait. |
| Outline | How detailed the outline you send is. |
| Room fill | How the hidden part of your room is filled: Smooth (default) or AI. |

## Limitations

- One viewer at a time, as above.
- Front only. The back of your head isn't modeled, so orbiting is limited to about 30° each way.
- Fast-moving hands can drop out of the outline for a moment.
- The room behind you is a still that refreshes every few seconds, and the part you were blocking is filled in, not real.
- It uses about 3 Mbps each way.
- Some company and school networks block this kind of call. It also relies on PeerJS's free servers, which have no uptime guarantee.
- Video goes directly between the two of you and nothing is stored, but the AI models load from Google, jsDelivr and Hugging Face.

## Ideas for later

- Better inpainting for busy backgrounds
- Self-hosted models and a dedicated relay server
- A Unity client, using Holopane's off-axis camera

## Development

- `src/sender/`: the camera side (segmentation, face and hand tracking, depth map, background plate)
- `src/receiver/`: the viewer side (3D mesh, room wall, head-coupled view)
- `src/call/`: the PeerJS connection
- `scripts/fit-head.mjs`: fits the head and torso models to MediaPipe's face

Add `?fakedepth=1` to the URL to test without the camera models (it uses a synthetic outline).

**Using a different head model.** Any head-and-neck mesh works (Y up, facing +Z, any units), plus a bust for the shoulders and chest. Put them in `assets/` and run:

```bash
node scripts/fit-head.mjs assets/YourHead.obj assets/YourBust.obj
```

That fits both meshes to the face tracker and rewrites `src/sender/headModel.js`. The original meshes Holocall uses aren't in this repo, only the fitted version (see [`assets/README.md`](assets/README.md)).

**Deploying your own copy.** Fork the repo, then in its settings set Pages → Source to **GitHub Actions**. Every push to `main` builds and publishes the site.

## Credits

These are also listed in the app under Settings → Credits.

**3D models**

- Head: [Male Head](https://sketchfab.com/3d-models/male-head-0247a25a04ba46b99629130277fe39b7) by [Alexander Antipov](https://sketchfab.com/Dessen), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: fitted to the face tracker and to your face as you move, with the scalp raised for hair.
- Shoulders and chest: [Male Base Head](https://sketchfab.com/3d-models/male-base-head-f7106b2aa16d493188cd73ae797aad52) by [ZEBandit3D](https://sketchfab.com/ZEBandit3D), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: only the part below the neck, made a little broader and deeper, and extended downward.
- Canonical face: [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google (Apache 2.0).

**Software and models**

- [MediaPipe](https://ai.google.dev/edge/mediapipe) by Google (Apache 2.0): Selfie Segmenter, Face Landmarker and Hand Landmarker
- [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) by Picsart AI Research (MIT): AI inpainting
- [Holopane](https://github.com/AndyFreire/holopane) (MIT): head-coupled perspective
- [Three.js](https://threejs.org), [PeerJS](https://peerjs.com) and [ONNX Runtime Web](https://onnxruntime.ai) (all MIT)
- Guided filter: He, Sun and Tang, 2010

## License

MIT (see [LICENSE](LICENSE)), except the head and torso geometry in `src/sender/headModel.js`, which is adapted from the two models above and stays under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
