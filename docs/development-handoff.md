# SilentVoice development handoff

Read [the sanitized audit](../tests/benchmarks/SILENTVOICE_TECHNICAL_AUDIT.md) first. This is a development checkpoint. Use main for Face and development/body-preservation for the incomplete Body work. Start a new repair branch from that development branch. Keep the preservation branch intact.

## Reconnect on the original laptop

In PowerShell start at the checkout root. The Face runtime is its sibling. Set the process-only variable SILENTVOICE_LOCAL to the private folder containing SilentVoice_ML, silentvoice_motion and silent_voice_starter. Keep all three projects and their data outside Git. Do not point a remote coding agent at private inputs without separate authorization.

```powershell
$repo = (Get-Location).Path
$face = (Resolve-Path ../face_research_codex).Path
$body = Join-Path $env:SILENTVOICE_LOCAL SilentVoice_ML
$motion = Join-Path $env:SILENTVOICE_LOCAL silentvoice_motion
```

Use each existing environment directly. Keep both Face environments because the GPU setup shares dependencies. Compare Get-FileHash -Algorithm SHA256 with face/validation/artifacts.sha256 relative to $face and body/validation/artifacts.sha256 relative to $body. The latter manifest and body/mathematics/preservation.md are on the development branch. Git contains no private backup.

### Face preview

```powershell
Push-Location $face
$prior = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $repo
    & .\.venv-gpu\Scripts\python.exe -P -B -m face.studio
} finally {
    $env:PYTHONPATH = $prior
    Pop-Location
}
```

Studio selects the organized checkout, loads the local detector, encoder and mesh, checks the locked temporal model against its selection and mixed head, then loads the selected states. Missing files require the authorized local backup. Complete two rounds of six voluntary poses. Close the viewer before using Body. Personal matching uses temporary centroids. The experimental graph cannot establish pain.

### Body geometry only

```powershell
Push-Location $motion
try {
    $task = 'models/pose_landmarker_full.task'
    if (!(Test-Path $task) -or (Get-FileHash $task).Hash -ne '4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad') { throw 'Check local pose task' }
    & .\.venv\Scripts\python.exe -B motion.py --camera 0
} finally { Pop-Location }
```

No subject, prediction or cloud flag. Q closes. For historical schema inspection only, after checking trusted local hashes, run from SilentVoice_ML with its own environment:

```powershell
Push-Location $body
try {
    & .\.venv\Scripts\python.exe -B -c "import joblib; d=joblib.load('models/posture_v11.joblib'); print(d['model'].n_features_in_, len(d['columns']))"
} finally { Pop-Location }
```

Expect 60 and 60. Never load untrusted pickle/joblib files. Do not use POLAR, V7, combined V11 or their downstream variants for posture claims. No motion.pt or V13 weights exist. The preserved category folders mirror source responsibilities. Follow body/mathematics/preservation.md to reconstruct flat imports outside Git. The standalone Face starter is separate from Studio.

## Next assignment for Claude Code

Correct POLAR mapping in a new version and rebuild the Body baseline. First add a failing regression check against the archive YAML and per-image actions. Require lying 8, sitting 2, standing 7. Re-extract from authorized originals to fresh paths, keep old artifacts immutable, document participant/source separation and freeze a new blinded evaluation. Fit baseline forests with validation-only model selection and report per-class recall, rejected samples and coverage. Never reuse the inspected test set for tuning. No new downloads or external processing without approval.

Later Face priorities include a consistent 0–16 target, independently measured AU intensities, true parameter-matched ablations, balanced real negative changes, identical live/training references and independent participant-level testing of calibration and abstention. Leave Sound, Spinal DL, Virtual Hardware, Multimodal DL, Digital Twin and Dashboard pending. Vishal owns the separate virtual hardware pipeline.
