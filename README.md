# RealTimeDepthRelight

MVP for browser-camera, DINOv2 depth, hand-controlled virtual lighting.

Run in the preferred environment:

```bash
conda activate freegeo
python scripts/download_models.py
python scripts/smoke_static.py
python app.py --host 0.0.0.0 --port 7860
```

Model layout:

- MediaPipe hand landmarker is bundled in the repository:
  `rtdr/assets/mediapipe/hand_landmarker.task`.
- DINOv2 source and checkpoints are downloaded by `scripts/download_models.py`
  into `models/depths/dinov2/`.
- `models/` is ignored by git. To use a different local model directory, set
  `RTDR_MODEL_ROOT` to either a relative path from the repository root or an
  absolute path.
- Optional override for the bundled hand model:
  `RTDR_HAND_LANDMARKER_PATH=custom/hand_landmarker.task`.

Remote webcam note: browsers usually require HTTPS or localhost for camera
permission. If the remote HTTP page cannot access the camera, use `--share` or
SSH port-forward the Gradio port to local `localhost`.

Latency notes:

- The live Gradio path now returns only the relit preview every frame.
- Depth visualization is a manual debug snapshot, not a per-frame output.
- The default depth update rate is every 3 frames. Lower it for less stale
  geometry; raise it for smoother hand/light interaction.
- On CUDA, DINOv2 depth defaults to fp16 via `RTDR_DTYPE=auto`.
- The live shader uses a bounded pseudo-3D sphere-light approximation, not a raw
  inverse-square point light and not a whole-frame exposure lift. It projects
  normalized depth into a coarse camera-space volume, then combines 3D distance,
  Z transport, low-frequency depth normals, local key/fill, and highlight
  rolloff before converting back to sRGB.
- The curated preset favors a hand-held glowing bulb: strong local illumination,
  finite falloff, warm but not orange tint, and a soft visible bulb overlay.
- `Light brightness` ranges from `0` to `30`. Values around `6-10` should be
  visibly bright; `15+` is intentionally strong for an exaggerated lamp effect.
- `Light radius / area` controls the finite local influence area. Larger values
  make the light softer and affect a wider area, but should not brighten the
  whole frame.
- The visible bulb is rendered as a small white-hot core plus subtle warm bloom.
  The larger visible change comes from surface lighting, not from a drawn circle.
- The lighting footprint is intentionally not a strict circular mask: depth,
  coarse normal direction, and a lightweight depth-visibility term modulate the
  falloff so foreground and background receive different amounts of light.
- While the hand is grabbing the bulb, the source depth is placed slightly
  behind the sampled hand surface and near-source hand visibility is relaxed.
  This avoids the palm/fingers blocking most of the light just because they are
  holding the virtual bulb.
- `Light size` controls source size if developer controls expose it. Around
  `0.45-0.55` behaves like a hand-held glowing sphere; lower values become
  tighter and harsher.
- `Diffuse wrap / softness`, `Influence range`, `Subtle fill`, `Exposure`,
  `Highlight rolloff`, and `Warmth` are the main visual controls.
- With hand mode enabled, the lamp only turns on when the hand touches the bulb.
  Pinching while touching moves it. Short MediaPipe dropouts are handled by
  hysteresis and grab grace frames.
- The bulb Z follows the estimated hand depth while grabbed, with a small
  behind-hand offset. After release, it keeps the last hand-derived Z instead of
  snapping back to the initial default plane.

WebGPU note:

WebGPU is useful for browser-side relighting, but it does not remove the need to
send camera frames to the server while DINOv2 runs remotely. A real WebGPU phase
should use a custom browser frontend: keep RGB webcam frames local, request only
depth/hand/light state from the server, and run the relighting shader in a
browser `<canvas>`.
