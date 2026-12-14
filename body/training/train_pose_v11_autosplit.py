"""Train classical posture classifiers from a Roboflow classification export.
Run from the existing SilentVoice_ML project directory. No old weights overwritten.
"""
import argparse, collections, hashlib, json, random, re
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from features import NAMES, make_detector, extract

LABELS = ['lying','sitting','standing']
SPLITS = {'train':'train','valid':'val','val':'val','validation':'val','test':'test','testing':'test','training':'train'}
ALIASES = {'lying':'lying','laying':'lying','lie':'lying','lying down':'lying','laying down':'lying','sitting':'sitting','sit':'sitting','standing':'standing','stand':'standing'}
EXTS={'.jpg','.jpeg','.png','.webp','.bmp'}
CSV=Path('data/pose_features_v11.csv')

def label_of(x):
    return ALIASES.get(re.sub(r'[_-]+',' ',str(x).strip().lower()))

def split_of(p):
    return next((SPLITS[x.lower()] for x in reversed(p.parts) if x.lower() in SPLITS),None)

def split_train_only(found):
    """Deduplicate before splitting; do not modify the original image folders."""
    items = sorted(found.items())
    parent = list(range(len(items)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    keys = {}
    readable = []
    for i, (p, (_, label)) in enumerate(items):
        try:
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
        readable.append(i)
        group = p.name.lower().split('.rf.')[0] if '.rf.' in p.name.lower() else None
        for key in [('sha', sha)] + ([('source', group)] if group else []):
            if key in keys:
                parent[find(i)] = find(keys[key])
            else:
                keys[key] = i
    groups = collections.defaultdict(list)
    for i in readable:
        groups[find(i)].append(items[i])
    unique = collections.defaultdict(list)
    conflicts = 0
    for members in groups.values():
        labels = {value[1] for _, value in members}
        if len(labels) != 1:
            conflicts += len(members)
            continue
        p, (_, label) = members[0]
        unique[label].append(p)
    rng = random.Random(42)
    result = collections.defaultdict(list)
    for c in LABELS:
        paths = sorted(unique[c]); rng.shuffle(paths)
        n = len(paths)
        if n < 15:
            raise SystemExit(f'{c}: only {n} unique source images; need at least 15 before feature extraction (and at least 5 usable per split).')
        held = min(max(5, round(n * 0.15)), (n - 5) // 2)
        result['test', c] = paths[:held]
        result['val', c] = paths[held:2*held]
        result['train', c] = paths[2*held:]
    print('Train-only dataset: automatic stratified 70/15/15 split (approximate).', flush=True)
    print('Unique source representatives:', sum(map(len, unique.values())),
          '| duplicate/unreadable/conflicting images omitted:', len(items)-sum(map(len, unique.values())),
          '| conflicting label images:', conflicts, flush=True)
    print('Auto-split counts:', {f'{s}/{c}':len(v) for (s,c),v in result.items()}, flush=True)
    return result


def index(root):
    root=Path(root)
    if not root.is_dir(): raise SystemExit(f'Folder not found: {root}. Extract the dataset ZIP first.')
    found={}
    def add(p,label):
        if not p.is_file() or p.suffix.lower() not in EXTS or label not in LABELS: return
        split=split_of(p.relative_to(root))
        if not split: return
        if p in found and found[p]!=(split,label): raise SystemExit(f'Conflicting labels: {p}')
        found[p]=(split,label)
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() in EXTS:
            label=next((label_of(x) for x in reversed(p.relative_to(root).parts[:-1]) if label_of(x)),None)
            add(p,label)
    # Roboflow classification CSV export: one-hot class columns or a single label column.
    for f in root.rglob('*.csv'):
        if f.name.lower() not in ('_classes.csv','classes.csv','labels.csv','_annotations.csv','annotations.csv'): continue
        df=pd.read_csv(f); df.columns=df.columns.str.strip()
        names={c.lower():c for c in df.columns}
        filecol=next((names[c] for c in ('filename','file_name','image','image_path','filepath','path') if c in names),None)
        if not filecol: continue
        target=next((names[c] for c in ('label','class','posture') if c in names),None)
        onehot={c:label_of(c) for c in df.columns if label_of(c)}
        for _,r in df.iterrows():
            if target: label=label_of(r[target])
            else:
                active=[v for c,v in onehot.items() if str(r[c]).strip().lower() in ('1','1.0','true')]
                label=active[0] if len(active)==1 else None
            if label: add(f.parent/str(r[filecol]),label)
    buckets=collections.defaultdict(list)
    for p,(s,c) in sorted(found.items()): buckets[(s,c)].append(p)
    print('Images by split/class:',{f'{s}/{c}':len(v) for (s,c),v in buckets.items()},flush=True)
    if found and {s for s,c in found.values()} == {'train'}:
        return split_train_only(found)
    for s in ('train','val','test'):
        for c in LABELS:
            if not buckets.get((s,c)):
                raise SystemExit(f'Missing {s}/{c}. Use the folder-based Roboflow classification export with train/valid/test and all 3 classes. If layout differs, share the folder tree; no labels will be guessed.')
    return buckets


def prepare(root,limit):
    buckets=index(root); rng=random.Random(42); rows=[]; coverage=[]; seen={}; groups={}; conflicts=[]
    # Process test/val first so exact duplicates or Roboflow variants cannot enter training.
    with make_detector() as det:
        for s in ('test','val','train'):
            for c in LABELS:
                paths=list(buckets[s,c]); rng.shuffle(paths); tried=usable=duplicates=0
                for p in paths:
                    if limit and s=='train' and usable>=limit: break
                    tried+=1
                    try: blob=p.read_bytes()
                    except OSError: continue
                    sha=hashlib.sha256(blob).hexdigest()
                    group=p.name.lower().split('.rf.')[0] if '.rf.' in p.name.lower() else None
                    prior=seen.get(sha) or (groups.get(group) if group else None)
                    if prior:
                        duplicates+=1
                        if prior[1]!=c: conflicts.append(str(p))
                        continue
                    seen[sha]=(s,c)
                    if group: groups[group]=(s,c)
                    frame=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
                    if frame is None: continue
                    h,w=frame.shape[:2]
                    if max(h,w)>960: frame=cv2.resize(frame,(round(w*960/max(h,w)),round(h*960/max(h,w))))
                    f,_=extract(det,frame)
                    if f is None or len(f)!=len(NAMES) or not np.isfinite(f).all(): continue
                    rows.append(dict(zip(NAMES,f),label=c,split=s,image=str(p.relative_to(root)),sha256=sha)); usable+=1
                    if usable%50==0: print(s,c,usable,flush=True)
                stat=dict(split=s,label=c,attempted=tried,usable=usable,duplicates_skipped=duplicates)
                coverage.append(stat); print(stat,flush=True)
    if conflicts: print('WARNING: possible conflicting duplicate labels:',len(conflicts),conflicts[:5])
    CSV.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(CSV,index=False)
    Path('data/pose_coverage_v11.json').write_text(json.dumps(coverage,indent=2))
    if not rows: raise SystemExit('No usable features. Check image format/visibility.')
    print('Saved',CSV)


def load_csv(path):
    df=pd.read_csv(path)
    if not set(NAMES+['label','split']).issubset(df.columns): raise SystemExit(f'{path}: missing expected columns')
    df=df[df.label.isin(LABELS)&df.split.isin(['train','val','test'])].copy()
    df[NAMES]=df[NAMES].apply(pd.to_numeric,errors='coerce')
    return df[np.isfinite(df[NAMES]).all(axis=1)].copy()


def parts(df):
    out={s:df[df.split==s].copy() for s in ('train','val','test')}
    for s,d in out.items():
        print(s,d.label.value_counts().to_dict())
        if min(d.label.value_counts().reindex(LABELS,fill_value=0))<5: raise SystemExit(f'{s} has fewer than 5 usable images for a class. Inspect coverage.')
    return out


def report(model,d):
    y=d.label.to_numpy(); p=model.predict(d[NAMES]); cm=confusion_matrix(y,p,labels=LABELS)
    return dict(rows=len(d),balanced_accuracy=float(balanced_accuracy_score(y,p)),recall={c:float(cm[i,i]/cm[i].sum()) for i,c in enumerate(LABELS)},confusion_matrix=cm.tolist(),labels=LABELS)


def train(new_csv,polar_csv,only_new=False):
    d=parts(load_csv(new_csv)); polar=None
    if not only_new and Path(polar_csv).exists(): polar=parts(load_csv(polar_csv))
    candidates=[]; results={}
    datasets={'new_only':d['train']}
    if polar is not None:
        datasets['combined']=pd.concat([d['train'],polar['train']],ignore_index=True).drop_duplicates(subset=NAMES+['label'])
    for source,tr in datasets.items():
        for name,cls in [('rf',RandomForestClassifier),('extra',ExtraTreesClassifier)]:
            key=source+'_'+name
            m=cls(n_estimators=250,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=-1)
            m.fit(tr[NAMES],tr.label)
            val=report(m,d['val']); pv=report(m,polar['val']) if polar else None
            rank=(val['balanced_accuracy'] if pv is None else (val['balanced_accuracy']+pv['balanced_accuracy'])/2,min(val['recall'].values()))
            results[key]={'new_validation':val,'polar_validation':pv,'train_counts':tr.label.value_counts().to_dict()}
            candidates.append((rank,key,m)); print(key,'validation:',round(rank[0],4),val['recall'],flush=True)
    _,key,m=max(candidates,key=lambda x:x[0]); result={'selected':key,'validation_candidates':results,'selected_new_test':report(m,d['test'])}
    if polar is not None: result['selected_polar_test']=report(m,polar['test'])
    for path in ('models/posture_v7.joblib','models/posture_polar.joblib'):
        if not Path(path).exists(): continue
        try:
            obj=joblib.load(path)
            if obj.get('mode','raw')!='raw' or list(obj['columns'])!=list(NAMES): continue
            result[Path(path).stem+'_new_test']=report(obj['model'],d['test'])
        except Exception as e: print('Old model comparison unavailable:',e)
    result['limitations']='Image-based splits (train-only datasets split approximately 70/15/15 after exact duplicate and Roboflow source-name grouping); participant independence and cross-dataset near-duplicates not verified. Scores conditional on MediaPipe feature extraction.'
    Path('models').mkdir(exist_ok=True)
    joblib.dump({'model':m,'columns':NAMES,'mode':'raw','name':key},'models/posture_v11.joblib')
    Path('models/posture_v11_metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='validation_candidates'},indent=2)); print('Saved models/posture_v11.joblib')

if __name__=='__main__':
    print('SilentVoice V11.1 | AUTO-SPLIT ENABLED', flush=True)
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['inspect','prepare','train']); p.add_argument('--root',default='data/pose_classification'); p.add_argument('--per-class',type=int,default=0,help='Optional cap on usable training images per class; 0 means all'); p.add_argument('--csv',default=str(CSV)); p.add_argument('--polar',default='data/polar_features.csv'); p.add_argument('--only-new',action='store_true'); a=p.parse_args()
    if a.per_class<0: p.error('--per-class cannot be negative')
    if a.command=='inspect': index(a.root)
    elif a.command=='prepare': prepare(Path(a.root),a.per_class)
    else: train(a.csv,a.polar,a.only_new)
