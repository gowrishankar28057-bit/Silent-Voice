"""Silent Voice: local, acted-expression learning demo. Not a medical device."""
import argparse
import csv
import time
import urllib.request
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASK = ROOT / 'face_landmarker.task'
DATA = ROOT / 'expressions.csv'
MODEL = ROOT / 'expression_model.joblib'
URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
       'face_landmarker/float16/1/face_landmarker.task')


def train():
    import numpy as np
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.metrics import classification_report
    if not DATA.exists():
        raise SystemExit('No data yet. Run collect first.')
    with DATA.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        features = [c for c in reader.fieldnames if c not in ('person', 'label')]
        rows = list(reader)
    if not rows or not features:
        raise SystemExit('No usable samples yet.')
    X = np.array([[float(r[k]) for k in features] for r in rows])
    y = np.array([int(r['label']) for r in rows])
    groups = np.array([r['person'] for r in rows])
    people = sorted(set(groups))
    if len(people) < 2 or any(set(y[groups == p]) != {0, 1} for p in people):
        raise SystemExit('Collect both labels for each of at least two consenting volunteers.')
    for p in people:
        for label in (0, 1):
            if ((groups == p) & (y == label)).sum() < 20:
                raise SystemExit(f'Collect at least 20 samples for each label for {p}.')
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced'))
    predictions = cross_val_predict(clf, X, y, groups=groups, cv=LeaveOneGroupOut())
    print(f'Acted-expression evaluation: {len(people)} volunteers, {len(y)} frames')
    print(classification_report(y, predictions, labels=[0, 1], target_names=['other/neutral', 'acted grimace'], zero_division=0))
    print('Frame-level demo metrics only; not clinical pain accuracy.')
    clf.fit(X, y)
    joblib.dump({'model': clf, 'features': features}, MODEL)
    print('Saved model:', MODEL)


def camera(args):
    import cv2
    import mediapipe as mp
    import numpy as np
    import joblib
    if args.mode == 'live' and not MODEL.exists():
        raise SystemExit('Train a model first: python silent_voice.py train')
    bundle = joblib.load(MODEL) if args.mode == 'live' else None
    if not TASK.exists():
        print('Downloading the official pretrained facial feature model...')
        temp = TASK.with_suffix('.download')
        urllib.request.urlretrieve(URL, temp)
        temp.replace(TASK)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(TASK)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=2, output_face_blendshapes=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise SystemExit('Cannot open camera. Close other camera apps or use --camera 1.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    samples = []
    feature_names = None
    history = deque()
    start = time.monotonic()
    last_stamp = -1
    last_sample = -1.0
    high_since = None
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print('Camera stopped returning frames.')
                    break
                now = time.monotonic()
                elapsed = now - start
                stamp = max(last_stamp + 1, int(now * 1000))
                last_stamp = stamp
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(image, stamp)
                display = frame.copy()
                h, w = frame.shape[:2]
                status = 'Unknown: show exactly one face'
                color = (0, 190, 255)
                detail = 'No valid expression data'
                if len(result.face_landmarks) == 1 and len(result.face_blendshapes) == 1:
                    scores = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
                    points = result.face_landmarks[0]
                    for pt in points:
                        cv2.circle(display, (int(pt.x*w), int(pt.y*h)), 1, (255, 220, 60), -1)
                    names = sorted(scores)
                    if feature_names is None:
                        feature_names = names
                    if names != feature_names:
                        raise RuntimeError('Feature schema changed; stop and check model version.')
                    status = 'Face detected - feature extraction'
                    color = (80, 220, 80)
                    detail = f'{len(names)} facial features'
                    if args.mode == 'collect':
                        status = 'Prepare expression' if elapsed < 3 else 'Collecting: ' + ('ACTED GRIMACE' if args.label else 'NEUTRAL / OTHER')
                        if elapsed >= 3 and now - last_sample >= 0.2:
                            samples.append([args.person, args.label] + [scores[k] for k in names])
                            last_sample = now
                        detail = f'Samples: {len(samples)} | {max(0, int(args.seconds + 3 - elapsed))} sec left'
                    elif args.mode == 'live':
                        if not all(k in scores for k in bundle['features']):
                            raise RuntimeError('Saved classifier uses incompatible facial features.')
                        probability = float(bundle['model'].predict_proba([[scores[k] for k in bundle['features']]])[0, 1])
                        if history and now - history[-1][0] > 0.5:
                            history.clear()
                            high_since = None
                        history.append((now, probability))
                        while history and now - history[0][0] > 1.0:
                            history.popleft()
                        smoothed = float(np.mean([p for _, p in history]))
                        if smoothed >= 0.70:
                            high_since = now if high_since is None else high_since
                            status = 'Grimace cues - observing'
                            color = (0, 190, 255)
                            if now - high_since >= 2.0:
                                status = 'Sustained grimace - demo review flag'
                                color = (60, 60, 255)
                        elif smoothed <= 0.30:
                            high_since = None
                            status = 'Low learned grimace cues (not pain-free)'
                        else:
                            high_since = None
                            status = 'Uncertain expression'
                            color = (0, 190, 255)
                        detail = f'Acted-grimace model score: {smoothed:.2f} (not pain probability)'
                    else:
                        detail = 'Brow down: %.2f | eye squint: %.2f' % (
                            max(scores.get('browDownLeft', 0), scores.get('browDownRight', 0)),
                            max(scores.get('eyeSquintLeft', 0), scores.get('eyeSquintRight', 0)))
                else:
                    history.clear()
                    high_since = None
                cv2.rectangle(display, (0, 0), (w, 82), (25, 25, 25), -1)
                cv2.putText(display, status, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
                cv2.putText(display, detail, (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 240, 240), 1, cv2.LINE_AA)
                cv2.putText(display, 'Silent Voice | Research demo only | Q to quit', (8, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.imshow('Silent Voice', display)
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    break
                if args.mode == 'collect' and elapsed >= args.seconds + 3:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if args.mode == 'collect' and samples:
        header = ['person', 'label'] + feature_names
        if DATA.exists():
            with DATA.open(newline='', encoding='utf-8') as f:
                if next(csv.reader(f), None) != header:
                    raise SystemExit('Existing CSV schema differs; back up the CSV before recollecting.')
        new = not DATA.exists()
        with DATA.open('a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(header)
            writer.writerows(samples)
        print(f'Saved {len(samples)} numeric feature rows to {DATA}')
    elif args.mode == 'collect':
        print('No valid samples captured.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['camera', 'collect', 'train', 'live'])
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--person', help='Pseudonymous volunteer ID, e.g. P01')
    parser.add_argument('--label', type=int, choices=[0, 1], help='0=neutral/other; 1=acted grimace')
    parser.add_argument('--seconds', type=int, default=15)
    args = parser.parse_args()
    if args.mode == 'collect' and (not args.person or args.label is None or args.seconds < 5):
        parser.error('collect needs --person P01 --label 0 or 1 --seconds 15 (minimum 5)')
    if args.mode == 'train':
        train()
    else:
        camera(args)


if __name__ == '__main__':
    main()
