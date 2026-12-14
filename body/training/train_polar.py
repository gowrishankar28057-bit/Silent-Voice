"""Train a separate posture RF from the YOLO-formatted POLAR ZIP. Run in project root."""
import argparse, collections, json, random, zipfile
from pathlib import Path, PurePosixPath
import cv2
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from features import NAMES, make_detector, extract

CLASSES = {2:'lying', 4:'sitting', 6:'standing'}
LABELS = sorted(CLASSES.values())


def index(z):
    names=set(z.namelist()); out=collections.defaultdict(list)
    for name in sorted(names):
        p=PurePosixPath(name)
        if p.suffix.lower() not in ('.jpg','.jpeg','.png') or len(p.parts)<3 or p.parts[-3]!='images': continue
        split=p.parts[-2]
        if split not in ('train','val','test'): continue
        ann=str(PurePosixPath(*p.parts[:-3], 'labels',split,p.stem+'.txt'))
        if ann not in names: continue
        lines=[s.split() for s in z.read(ann).decode('utf-8-sig').splitlines() if s.strip()]
        # A single annotated person: avoids assigning another person's label to MediaPipe's detection.
        if len(lines)!=1 or len(lines[0])!=5: continue
        try:
            cls=int(lines[0][0]); bbox=list(map(float,lines[0][1:]))
        except ValueError: continue
        if cls in CLASSES and all(np.isfinite(bbox)) and min(bbox[2:])>0:
            out[(split,CLASSES[cls])].append((name,bbox))
    return out


def prepare(path, limit):
    rng=random.Random(42); rows=[]; stats=[]
    with zipfile.ZipFile(path) as z:
        buckets=index(z)
        print('Available single-person images:', {str(k):len(v) for k,v in buckets.items()},flush=True)
        if any(not buckets.get((s,c)) for s in ('train','val','test') for c in LABELS):
            raise SystemExit('Missing expected split/classes. Use the YOLO-formatted POLAR.zip linked in the guide.')
        with make_detector() as det:
            for (split,label),items in sorted(buckets.items()):
                rng.shuffle(items); target=limit if split=='train' else max(50,limit//4)
                accepted=attempted=0
                for name,bbox in items:
                    if accepted>=target: break
                    attempted+=1
                    frame=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
                    if frame is None: continue
                    h,w=frame.shape[:2]
                    if max(h,w)>960: frame=cv2.resize(frame,(round(w*960/max(h,w)),round(h*960/max(h,w))))
                    f,pts=extract(det,frame)
                    if f is None or not np.isfinite(f).all(): continue
                    # Require detected torso center inside the labelled person box (with small tolerance).
                    x=np.mean([pts[i].x for i in (11,12,23,24)]); y=np.mean([pts[i].y for i in (11,12,23,24)])
                    bx,by,bw,bh=bbox
                    if abs(x-bx)>.6*bw or abs(y-by)>.6*bh: continue
                    rows.append(dict(zip(NAMES,f),label=label,split=split,image=name)); accepted+=1
                    if accepted%100==0: print(split,label,accepted,flush=True)
                stats.append(dict(split=split,label=label,attempted=attempted,usable=accepted))
                print(stats[-1],flush=True)
    Path('data').mkdir(exist_ok=True); pd.DataFrame(rows).to_csv('data/polar_features.csv',index=False)
    Path('data/polar_coverage.json').write_text(json.dumps(stats,indent=2))
    if not rows: raise SystemExit('No usable poses.')


def evaluate(model, df, cols):
    y=df.label; pred=model.predict(df[cols]); rep=classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0)
    return dict(balanced_accuracy=balanced_accuracy_score(y,pred), lying_recall=rep['lying']['recall'], classification_report=rep, confusion_matrix=confusion_matrix(y,pred,labels=LABELS).tolist(), labels=LABELS, rows=len(df))


def train(include_old):
    df=pd.read_csv('data/polar_features.csv'); tr=df[df.split=='train'].copy(); val=df[df.split=='val']; te=df[df.split=='test']
    for n,d in [('train',tr),('val',val),('test',te)]:
        if set(d.label)!=set(LABELS): raise SystemExit(f'{n} missing classes: {d.label.value_counts().to_dict()}')
    if include_old:
        old=pd.read_csv('data/features.csv'); old=old[(old.split=='train') & old.label.isin(LABELS)]
        if not old.empty: tr=pd.concat([tr,old[NAMES+['label']]],ignore_index=True)
    model=RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight='balanced_subsample',random_state=42,n_jobs=-1)
    model.fit(tr[NAMES],tr.label)
    report={'new_validation':evaluate(model,val,NAMES),'new_test':evaluate(model,te,NAMES),'train_counts':tr.label.value_counts().to_dict()}
    if Path('models/posture.joblib').exists():
        old=joblib.load('models/posture.joblib'); report['old_test']=evaluate(old['model'],te,old['columns'])
    Path('models').mkdir(exist_ok=True); joblib.dump({'model':model,'columns':NAMES},'models/posture_polar.joblib')
    Path('models/polar_metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['inspect','prepare','train']); p.add_argument('--zip',default='data/POLAR.zip'); p.add_argument('--per-class',type=int,default=400); p.add_argument('--include-old-train',action='store_true'); a=p.parse_args()
    if a.per_class<20: p.error('--per-class must be at least 20')
    if a.command=='inspect':
        with zipfile.ZipFile(a.zip) as z: print(json.dumps({f'{s}/{c}':len(v) for (s,c),v in index(z).items()},indent=2))
    elif a.command=='prepare': prepare(a.zip,a.per_class)
    else: train(a.include_old_train)
