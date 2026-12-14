"""Train optional NTU action classifier from authorized original skeleton ZIP.
No clinical pain labels. Training/evaluation separated by person.
"""
import argparse, json, re, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from motion_core import NTU,normalize,describe

LABELS={44:'touch_head',45:'touch_chest',46:'touch_back',47:'touch_neck'}
OTHER={1,2,3,4,8,9,10,11,12,18,20,23,25,28,34,35,36,37,38,39,40}

def parse(raw):
    lines=iter(raw.decode('utf-8-sig').splitlines()); n=int(next(lines)); frames=[]
    for _ in range(n):
        bodies=[]
        for _ in range(int(next(lines))):
            next(lines); j=int(next(lines)); data=[next(lines).split() for _ in range(j)]
            if j!=25: continue
            xy=np.array([[float(data[i][5]),float(data[i][6])] for i in NTU])
            if any(int(float(data[i][-1]))!=2 for i in NTU): continue
            p=normalize(xy)
            if p is not None: bodies.append(p)
        frames.append(bodies[0] if len(bodies)==1 else None)
    return frames

def main():
    p=argparse.ArgumentParser(); p.add_argument('--zip',type=Path,required=True); p.add_argument('--per-class',type=int,default=350); a=p.parse_args()
    X=[]; y=[]; groups=[]; by=defaultdict(list); rng=np.random.default_rng(42)
    with zipfile.ZipFile(a.zip) as z:
        for name in z.namelist():
            m=re.search(r'S\d+C\d+P(\d+)R\d+A(\d+)\.skeleton$',name,re.I)
            if m:
                person,action=map(int,m.groups()); label=LABELS.get(action,'other' if action in OTHER else None)
                if label: by[label].append((name,person))
        if set(by)!=set(LABELS.values())|{'other'}: raise SystemExit('Expected NTU60 raw .skeleton files with action IDs; check the ZIP.')
        for label,files in sorted(by.items()):
            rng.shuffle(files); count=0
            for name,person in files:
                if count>=a.per_class: break
                try: frames=parse(z.read(name))
                except (ValueError,StopIteration,IndexError): continue
                # Kinect nominal 30fps; 20 samples spaced 3 frames apart (~2 sec).
                # Center window, no padding or interpolation across lost frames.
                if len(frames)<58: continue
                start=(len(frames)-58)//2; seq=frames[start:start+58:3]
                if len(seq)!=20 or any(x is None for x in seq): continue
                f=describe(seq)
                if f is not None: X.append(f); y.append(label); groups.append(person); count+=1
            print(label,count,flush=True)
    if len(X)<50: raise SystemExit('Too few usable sequences.')
    X=np.asarray(X); y=np.asarray(y); groups=np.asarray(groups)
    split=None
    for i,j in GroupShuffleSplit(n_splits=30,test_size=.25,random_state=42).split(X,y,groups):
        if set(y[i])==set(y[j])==set(by): split=(i,j); break
    if split is None: raise SystemExit('Not enough independent participants per action.')
    i,j=split; model=RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight='balanced_subsample',random_state=42,n_jobs=-1)
    model.fit(X[i],y[i]); pred=model.predict(X[j]); metrics={'balanced_accuracy':balanced_accuracy_score(y[j],pred),'classification_report':classification_report(y[j],pred,output_dict=True,zero_division=0),'train_subjects':len(set(groups[i])),'test_subjects':len(set(groups[j])),'train_clips':len(i),'test_clips':len(j),'source':'NTU RGB+D 60 performed actions; not clinical pain; webcam domain shift untested'}
    Path('models').mkdir(exist_ok=True); joblib.dump({'model':model,'version':1},'models/behavior.joblib'); Path('models/behavior_metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
