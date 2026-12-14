# Development archive | Invalid POLAR posture labels

Do not deploy or present the POLAR, V7 or combined V11 results as posture accuracy. The unchanged train_polar.py line 12 maps 2/4/6 to lying/sitting/standing. The original YAML and every one of 6,750 joined action annotations give sit/walk/bendover respectively (2,250 each). Correct target IDs are lying 8, sitting 2, standing 7. Withhold dependent exports, mixed V12/V13 candidates and live labels. Rebuild from the original archive after review. Renaming rows cannot recover absent classes. Keep old outputs isolated. No V12/V13, behavior, bed or MotionNet trained checkpoint was found.

## Existing calculations

- features.py centers 15 MediaPipe landmarks at the midpoint of hips, divides xyz by projected torso length and appends visibility. Mask weak coordinates. The 60-vector feeds forests averaging class frequencies across leaves. V11 compares 250-tree balanced Random Forest and Extra Trees by mean validation balanced accuracy. V13 proposes camera weighting, a minimum recall criterion, a 0.55 score and 0.10 margin gate.
- motion_core.py projects 13 joints to normalized xy. Eight wrist distances, four joint angles and 26 coordinates give 38 values. Across 20 samples concatenate mean, standard deviation, tenth percentile and 13 mean plus 13 maximum displacements for 140 features. NTU uses performer grouping. The separate SLP path needs verified pose order. V13 gesture proximity requires three observations across at least 0.65 seconds. Projected nearness establishes neither contact nor pain.
- MotionNet uses 30 frames of 33 shoulder-centered xy and visibility triples. Linear 99 to 64, LayerNorm, ReLU, dropout 0.15, two 64-unit LSTMs with dropout 0.2 and final hidden to four logits. 73,348 parameters. Cross entropy, AdamW 0.001, participant split. Only two still sequences from one folder were present.

## Restore historical imports

Keep the original private projects. To reconstruct in empty private folders outside Git, flatten the six body category directories' direct Python files plus training/requirements.txt into SilentVoice_ML. Separately flatten only files from their motionnet subdirectories into silentvoice_motion. This preserves sibling imports and paths relative to the script. Never mix the two train.py files. Run from each restored project root with its own environment. Reconnect authorized data/ and models/ locally. Verify validation/artifacts.sha256 from SilentVoice_ML. Both pose tasks share the same digest. Aggregates are wrapped with a status field for review, not drop-in training inputs. Do not import download_data.py as it starts a download. Keep Gemini disabled.

Archive SHA-256 relative to SilentVoice_ML

    e1d3a43bce227fece03d368b522b258ca525462144b1bb10f953653ca4ddf5af  data/nturgbd_skeletons.zip
    62daf3a8c6adc2959deddba077500221e1a8607d5328862950dd8ea7737c03ab  data/POLAR.zip
    fa9f82afa3a1ccb17e7e99966ed45e0cc027f35039402b64bfd27c228ee02760  data/SLP_MICCAI19.zip
