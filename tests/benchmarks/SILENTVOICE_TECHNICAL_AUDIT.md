# SilentVoice technical audit | Sanitized development record

15 December 2026. Base revision 14a99b450fc50113db6735eecb338aa2373ccc93. Body source snapshot 305fdcd165cd4fdc4a52cdffa5a8b7764dc950dc on development/body-preservation. This summarizes the earlier local audit. No new training or live evaluation was undertaken during preservation.

## Evidence scorecard

These percentages express engineering judgments about available evidence. They are not accuracy estimates, clinical validation or final approval.

| Module | Math /20 | Data /15 | Training /20 | Independent validation /20 | Live /15 | Reproducibility /10 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Face |18|10|15|6|11|8|68%|
| Body |14|5|9|2|5|6|41%|

Other modules were unverified in the inspected code. The integration contract earned documentation credit only. Separate teammate work was outside scope.

## Face

- face/models/legacy_arpt/v01.py:10–18 implements PSPI = AU4 + max(AU6,AU7) + max(AU9,AU10) + AU43. Five intensities 0–5 and a binary closure yield 0–16. Test inputs gave 0,16,9. train_hybrid.py:10–32 uses 16 frames, normalized six AUs and six quality values, a 48-unit GRU, three exponential pools, quality-biased attention and a clipped prior plus four times a learned residual. Hybrid has 16,689 parameters. Check the older experimental_image_baseline.py:27 ceiling of 15 before reuse.
- All 15 legacy checks and 36 temporal lock entries matched locally. Replayed 36 corrected synthetic checkpoints. All 72 MAE/RMSE comparisons agreed within 1.2e-7. Original three-seed blend MAE 0.731648, RMSE 0.976403. Corrected synthetic macro MAE 0.720059 blend, 0.746096 Hybrid, 0.747344 adaptive, 0.767052 LSTM and 0.769686 GRU. Results are generator-specific. See face/validation/synthetic.csv and benchmarks. The 144 validation runs favored batch 32 overall and 64 for Hybrid.
- A separate observer-rating task used 18 binary features, an 18→16→1 network and a scaled sigmoid on 1–7. Five outer participant folds and three inner folds, 547 examples across 211 groups. Recorded subject MAE 0.734719 versus median baseline 0.922278, row RMSE 0.923561. No equivalent live extractor.
- A single-image candidate produced 40 false alerts on 40 synthetic negatives despite 27/27 correct forced decisions on eligible selected posed photos. The mixed difference classifier used only synthetic negative changes. On 102 additional posed pairs, 35 excluded, 16 unclear, 37/51 clear correct and 11 false alerts. Neither test measures live pain.
- face/models/temporal.py:7–69 consumes 16 triples of appearance score, baseline distance and sharpness. GRU16, attention and logit residual with learned positive decay rates. All eight model metrics replayed on cached features. Only 37 synthetic videos (19/8/10). Selected adaptive ensemble detected 1/5 positives, cleared 3/5 negatives and abstained six times. Forced accuracy 7/10 versus LSTM 10/10. Do not switch winners using these test results.
- face/inference/personal.py:22–53 compares normalized ResNet-18 features to six personal pose centroids and needs five recent matches. Studio adds mesh movement proxies and a separate trend. These are not measured FACS intensities. Blank input withheld a score. Recorded stress checks let 9/12 partly occluded images through. Personal calibration, live timing, occlusion and participant generalization need fresh blinded evaluation. No verified medical output.

## Body

**Critical defect.** body/training/train_polar.py:12 maps 2/4/6 to lying/sitting/standing. Checking all 6,750 extracted rows against the archive actions yielded sit/walk/bendover, 2,250 each. Zero matched the intended targets. Correct target IDs are 8/2/7 respectively. Rebuild from original examples after independent mapping checks. Do not relabel the existing table or trust dependent classifiers, mixed training or exports.

- The three archives occupy 22.28 GB compressed and about 30.93 GB unpacked. Skeleton metadata showed 56,880 files with 40 performer codes. The overhead archive had 29,430 PNGs. Presence of an archive does not prove training.
- body/preprocessing/features.py:7–34 uses 15 hip-centered, torso-normalized joints with visibility, yielding 60 features. Forests average class probabilities. The 20-frame motion descriptor has 140 values. Separate MotionNet takes 30×99, projects to 64, uses two 64-unit LSTMs and four logits. A zero-input pass confirmed 2×4 output and 73,348 parameters. Only two still clips in one folder. No fitted MotionNet evidence.
- All 34 Body unit tests passed but missed label semantics. Replayed balanced accuracies of 93.24% POLAR, 93.33% V7 and 92.80% combined V11 on corrupted targets are invalid for posture. V11 reached 60.36% on 150 eligible examples from another image split with unverified subject independence. An older model achieved 84.94% ordinary accuracy but missed all 116 lying examples. See body/validation/historical.
- V13 expects missing weights. V12, behavior, bed and motion checkpoints also absent. One camera validation row, no train/test partitions. Hold all posture claims. Geometry alone can be rehearsed locally. Hand proximity cannot identify physical contact or pain.

## Operating conditions and priorities

Audited on Windows, Python 3.13, 16 GB RAM, a 6 GB RTX laptop GPU with CUDA 12.6 PyTorch 2.10 and TorchVision 0.25. GPU inference worked. The separate motion environment used CPU PyTorch. OpenCV package overlap and flat versus organized imports need regression checks. At inspection about 91 GiB disk was free. No combined-stream performance budget established.

First correct label lineage, verify permissions, freeze participant-disjoint partitions and preserve the old outputs. Rebuild into new directories only. Prioritize coverage, class-specific failures and per-person uncertainty. Then address Face scale, calibration, occlusion and independent live testing. See [development handoff](../../docs/development-handoff.md). Private data, trained models and individual records are intentionally excluded.
