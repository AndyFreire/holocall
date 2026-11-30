# Assets

- `canonical_face_model.obj`: MediaPipe's canonical face model (Google, [Apache License 2.0](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE)), from [`mediapipe/modules/face_geometry/data`](https://github.com/google-ai-edge/mediapipe/tree/master/mediapipe/modules/face_geometry/data). Its 468 points are numbered the same as the face tracker's, which is how the head model is placed on your face.

## The head and body models

Holocall's head and torso come from two base meshes, credited in the [README](../README.md#credits) and in the app (Settings → Credits):

- `MaleHead.obj`: [Male Head](https://sketchfab.com/3d-models/male-head-0247a25a04ba46b99629130277fe39b7) by [Alexander Antipov](https://sketchfab.com/Dessen) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), the head-and-neck shape behind your face.
- `MaleBust.obj`: [Male Base Head](https://sketchfab.com/3d-models/male-base-head-f7106b2aa16d493188cd73ae797aad52) by [ZEBandit3D](https://sketchfab.com/ZEBandit3D) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): only what's below the neck is used, extended downward, for your shoulders and chest.

Those two files aren't in this repository: the app only uses the fitted copy that `scripts/fit-head.mjs` wrote into [`src/sender/headModel.js`](../src/sender/headModel.js). To run the fit again, download them from those pages (OBJ) into this folder under those names, or use your own meshes (see "Using a different head model" in the README).
