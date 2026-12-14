# Face studio | development milestone

Launch from the private runtime directory as described in development.md, with the checkout root on PYTHONPATH and Python safe path mode.

    .\.venv-gpu\Scripts\python.exe -P -B -m face.studio

Install the optional packages from face/training/studio.txt in a compatible environment. Use the contrib OpenCV wheel instead of the regular wheel in that environment. Store the [Google Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) privately as checkpoints/face_landmarker.task. The loader verifies its SHA-256. No weights are distributed. No microphone input is used.

## Personal pose matching

Click Capture this pose when ready. Each of six voluntary poses is sampled twice. Twelve normalized 512-dimensional ResNet features per example are averaged and normalized again. The two examples define a class centroid. Prediction uses cosine distance with a class-specific rejection radius based on repeatability, an ambiguity margin and five of six recent votes. These heuristics are uncalibrated. Labels describe the taught poses only. They do not identify the presenter, infer an emotional state or diagnose pain. Examples remain in memory. The profile persists across tracking loss until New setup is confirmed or the window closes. Reset before changing presenters.

## Independent display channels

The lower trace uses the existing frozen adaptive temporal model on 16 observations with the personal resting centroid. The displayed index is 100 times the model output. It is not a percentage, a calibrated probability or pain intensity. The resting rule can override the label. Personal matching and temporal results can disagree. Neither is evidence of clinical validity.

The mesh and bars come from MediaPipe. Movement bars are relative blendshape proxies, not FACS intensities or evidence used by the temporal model. Blink is not AU43. Calibrated AU extraction, uncertainty, real head yaw testing, independent personal accuracy and clinical validation remain open. The original six-channel ARPT model is unchanged.

## Measured checks

31 local tests passed with existing private assets, including synthetic mesh detection, rejection of repeated examples, pose matching on artificial vectors, and blank-frame reset. The integrated camera opened with CUDA for the image encoder, CPU for the mesh and temporal inference. User review pending. No measured personal accuracy.

Run python -P -B -m face.studio_stress from the same runtime. The first 12 sorted synthetic neutral portraits passed the two-detector gate in 12/12 originals, 12/12 in-plane 20-degree rolls, 0/12 darkened frames and 0/12 blank frames. Nine of twelve partially obscured images still passed. Occlusion rejection is incomplete. Median front-end latency was 19.9 ms across 60 cases, excluding rendering and classification. This is a software check, not a generalization benchmark.
