"""SLP MICCAI19 RGB upgrade. Run from the existing SilentVoice_ML root."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

COVERS = ('uncover', 'cover1', 'cover2')
LABELS = ('supine', 'left_lateral', 'right_lateral')
OUT = Path('data/slp')


def index(z):
    rows = []
    for name in z.namelist():
        parts = PurePosixPath(name.replace('\\', '/')).parts
        if len(parts) < 5 or PurePosixPath(name).suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        for i in range(2, len(parts)-2):
            if parts[i].lower() != 'rgb' or parts[i+1].lower() not in COVERS:
                continue
            if i+3 != len(parts):
                continue
            lab, subject = parts[i-2].lower(), parts[i-1]
            if lab not in ('danalab','simlab') or not subject.isdigit():
                continue
            m = re.search(r'(\d+)$', PurePosixPath(parts[-1]).stem)
            if m:
                rows.append((lab, subject, parts[i+1].lower(), int(m.group(1)), name))
    if not rows:
        raise ValueError('No expected lab/subject/RGB/cover/image files found. Inspect ZIP paths.')
    keys = [r[:4] for r in rows]
    if len(keys) != len(set(keys)) or not all(1 <= r[3] <= 45 for r in rows):
        raise ValueError('Unexpected duplicate or out-of-range pose IDs; inspect archive before labeling.')
    return sorted(rows)


def image(z, name):
    import cv2, numpy as np
    return cv2.imdecode(np.frombuffer(z.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)


def inspect(path):
    import cv2, numpy as np
    OUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as z:
        print('First archive entries:', *z.namelist()[:20], sep='\n')
        rows = index(z)
        print('RGB counts by setting and cover:', Counter((r[0],r[2]) for r in rows))
        # Local review sheet, not an export for cloud services.
        subjects = sorted({r[:2] for r in rows if r[0]=='danalab'})[:2]
        if not subjects: subjects=sorted({r[:2] for r in rows})[:2]
        for lab, subject in subjects:
            sheet = np.full((3*220, 3*220, 3), 30, np.uint8)
            lookup = {r[3]:r[-1] for r in rows if r[:3]==(lab,subject,'uncover')}
            for k, pose in enumerate((1,8,15,16,23,30,31,38,45)):
                y,x=divmod(k,3); y*=220; x*=220
                if pose in lookup:
                    frame=image(z,lookup[pose])
                    if frame is not None:
                        h,w=frame.shape[:2]; scale=min(210/w,190/h)
                        t=cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale))))
                        sheet[y+25:y+25+t.shape[0],x:x+t.shape[1]]=t
                cv2.putText(sheet,f'Pose {pose}',(x+5,y+20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.imwrite(str(OUT/f'inspect_{lab}_{subject}.jpg'),sheet)
        print('Inspect local contact sheets in', OUT, 'before confirming the posture order.')


def prepare(path, order, limit):
    import pandas as pd
    from features import NAMES, make_detector, extract
    OUT.mkdir(parents=True, exist_ok=True)
    data=[]
    with ZipFile(path) as z:
        rows=index(z)
        if limit:
            allowed=set(sorted({r[:2] for r in rows if r[0]=='danalab'})[:limit])
            rows=[r for r in rows if r[:2] in allowed or r[0]=='simlab']
        if not rows: raise ValueError('No selected RGB images')
        with make_detector() as det:
            for i,(lab,subject,cover,pose,name) in enumerate(rows,1):
                frame=image(z,name)
                f,_=extract(det,frame) if frame is not None else (None,None)
                row={'lab':lab,'subject':f'{lab}/{subject}','cover':cover,'pose_id':pose,'label':order[(pose-1)//15],'valid':int(f is not None)}
                if f is not None: row.update(dict(zip(NAMES,map(float,f))))
                data.append(row)
                if i%100==0 or i==len(rows): print(f'{i}/{len(rows)} images; {sum(r["valid"] for r in data)} usable',flush=True)
    pd.DataFrame(data,columns=['lab','subject','cover','pose_id','label','valid',*NAMES]).to_csv(OUT/'features.csv',index=False)
    print('Saved', OUT/'features.csv')


def fit(df, columns, out):
    import pandas as pd, numpy as np, joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    home=df[df.lab=='danalab']; hospital=df[df.lab=='simlab']
    if home.subject.nunique()<5: raise ValueError('Need at least 5 distinct danaLab subjects; use more for meaningful results.')
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(home,groups=home.subject))
    train_all,valid_all=home.iloc[a],home.iloc[b]
    assert not set(train_all.subject)&set(valid_all.subject)
    train=train_all[train_all.valid==1]
    if set(train.label)!=set(LABELS): raise ValueError('All three classes need usable training landmarks.')
    model=RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight='balanced_subsample',random_state=42,n_jobs=-1)
    model.fit(train[columns],train.label)
    def evaluate(d):
        result={'images':len(d),'subjects':int(d.subject.nunique())}
        u=d[d.valid==1]
        result.update(usable_images=len(u),tracking_coverage=len(u)/len(d) if len(d) else None)
        if len(u):
            probs=model.predict_proba(u[columns]); idx=probs.argmax(axis=1)
            pred=model.classes_[idx]; accepted=probs.max(axis=1)>=.7
            result.update(balanced_accuracy_on_usable=float(balanced_accuracy_score(u.label,pred)),classification_report=classification_report(u.label,pred,labels=list(LABELS),output_dict=True,zero_division=0),confusion_matrix=confusion_matrix(u.label,pred,labels=list(LABELS)).tolist(),accepted_fraction_all=float(accepted.sum()/len(d)),correct_and_accepted_fraction_all=float(((pred==u.label.to_numpy())&accepted).sum()/len(d)))
        return result
    report={'labels':list(LABELS),'train_subjects':int(train_all.subject.nunique()),'train_images':len(train_all),'usable_train_images':len(train),'validation':evaluate(valid_all),'hospital_test':evaluate(hospital),'validation_by_cover':{c:evaluate(valid_all[valid_all.cover==c]) for c in COVERS},'hospital_by_cover':{c:evaluate(hospital[hospital.cover==c]) for c in COVERS}}
    joblib.dump({'model':model,'columns':columns,'domain':'overhead RGB in-bed posture only'},out/'bed_posture.joblib')
    (out/'bed_metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    i=sub.add_parser('inspect'); i.add_argument('--zip',type=Path,required=True)
    prep=sub.add_parser('prepare'); prep.add_argument('--zip',type=Path,required=True); prep.add_argument('--order',nargs=3,choices=LABELS,required=True,help='Verified labels for pose IDs 1-15,16-30,31-45'); prep.add_argument('--limit-subjects',type=int,default=0)
    sub.add_parser('train')
    args=p.parse_args()
    if args.cmd=='inspect': inspect(args.zip)
    elif args.cmd=='prepare':
        if set(args.order)!=set(LABELS): p.error('Order must contain each posture exactly once')
        if args.limit_subjects<0: p.error('Limit must be nonnegative')
        prepare(args.zip,args.order,args.limit_subjects)
    else:
        import pandas as pd
        from features import NAMES
        fit(pd.read_csv(OUT/'features.csv'),NAMES,'models')

if __name__=='__main__': main()
