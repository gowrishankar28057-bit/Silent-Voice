# Face development checkpoint

Development only. No clinical claims or final approval. Run commands from the original private working directory, with the repository root on PYTHONPATH. Use Python 3.13 with -P to prevent the working directory from shadowing the imported package. Preserve the existing local runtime, legacy_arpt directory, caches, checkpoints and reports. No patient images, credentials, videos or weights belong in Git.

    $env:PYTHONPATH = (Resolve-Path ..\Silent-Voice).Path
    .\.venv-gpu\Scripts\python.exe -P -B -m face.camera --self-test
    .\.venv-gpu\Scripts\python.exe -P -B -m face.jury
    .\.venv-gpu\Scripts\python.exe -P -B -m face.personal

For a clean synthetic run from repository root, install face/training/requirements.lock with pip --require-hashes on Windows x64. Run python -B -m face.train --device cpu --batch 32. Historical reproduction uses python face/models/legacy_arpt/train_hybrid.py --epochs 15 --out runs/reproduction. Historical hashes and audit.py target the original private layout. Aggregate synthetic errors in synthetic.csv are exploratory. Archived scripts may need their original local inputs. Never run acquisition scripts without permission.

The private preview requires the exact ResNet-18 and YuNet hashes in camera.py. Temporal inference additionally requires the mixed classifier, temporal lock and selection metadata. Regeneration from authorized files uses modules face.posed, face.paired, face.sequence_data and face.temporal with private manifests. Do not reuse prior test labels for tuning. The repository alone cannot reproduce restricted runs. Personal mode is a session-only pose matching prototype.

The temporal candidate uses quality-weighted exponential pooling, attention and a learned logit residual. It does not estimate PSPI. In test.json, the validation-selected hybrid made four correct decisions and six abstentions on ten held-out generated videos. LSTM made nine correct decisions and one abstention. In fresh.json, the underlying change model raised 11 false alerts on 80 low-rated human pairs. Separate observer rating regression in results.json used 547 records and 211 participant groups. Subject-macro error was 0.735 rating points on a 1–7 scale. No independent live accuracy established. Expressions alone cannot determine pain.

Sources include [Delaware Pain Database](https://osf.io/2x8r5/) by Mende-Siedlecki et al. and [SynPAIN](https://huggingface.co/datasets/TaatiTeam/SynPAIN). Respect participant restrictions and data-owner terms. Use private approved storage.
