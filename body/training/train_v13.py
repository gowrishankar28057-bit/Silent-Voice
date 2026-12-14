"""Select posture ML on camera validation; keep public and camera-only options."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
from posture_v7 import RAW
LABELS=['lying','sitting','standing']


def read(path):
    d=pd.read_csv(path); d[RAW]=d[RAW].apply(pd.to_numeric,errors='coerce')
    return d[d.label.isin(LABELS)&np.isfinite(d[RAW]).all(axis=1)].copy()


def evaluate(model,d):
    p=model.predict_proba(d[RAW]); ix=np.argsort(p,axis=1); best=ix[:,-1]; score=p[np.arange(len(p)),best]; margin=score-p[np.arange(len(p)),ix[:,-2]]
    raw=np.asarray(model.classes_,dtype=object)[best]; filtered=raw.copy(); filtered[(score<.55)|(margin<.10)]='unknown'
    def summary(pred):
        cm=confusion_matrix(d.label,pred,labels=LABELS+['unknown'])[:3,:]
        recall=cm.diagonal()/cm.sum(1)
        return {'balanced_accuracy':float(recall.mean()),'recall':dict(zip(LABELS,recall.tolist())),'confusion_matrix':cm.tolist(),'coverage':float(np.mean(pred!='unknown'))}
    return {'raw':summary(raw),'filtered':summary(filtered)}


def main():
    files=sorted(Path('data/camera_v12').glob('*.csv'))
    if not files: raise SystemExit('No V12 camera samples. Record train, val and test separately using camera_calibrate_v12.py.')
    local=pd.concat([read(f) for f in files],ignore_index=True)
    if local.groupby('session').split.nunique().max()>1: raise SystemExit('Session overlap between splits.')
    parts={s:local[local.split==s].copy() for s in ('train','val','test')}
    for s,d in parts.items():
        counts=d.label.value_counts().reindex(LABELS,fill_value=0)
        if counts.min()<10: raise SystemExit(f'{s} requires >=10 usable samples in each class: {counts.to_dict()}')
    candidates={}
    for name in ('posture_v12','posture_v11','posture_v7','posture_polar','posture'):
        p=Path('models')/(name+'.joblib')
        if p.exists():
            obj=joblib.load(p)
            if obj.get('mode','raw')=='raw' and list(obj['columns'])==list(RAW) and set(obj['model'].classes_)==set(LABELS): candidates[name]=obj
    sources=[]
    for path in ('data/pose_features_v11.csv','data/polar_features.csv'):
        if Path(path).exists():
            df=read(path); sources.append(df[df.split=='train'])
    cam=parts['train']; training={'camera_only':(cam,np.ones(len(cam)))}
    if sources:
        base=pd.concat(sources,ignore_index=True).drop_duplicates(subset=RAW+['label']); tr=pd.concat([base,cam],ignore_index=True)
        weights=np.ones(len(tr))
        for c in LABELS:
            mask=cam.label.eq(c).to_numpy(); weights[len(base):][mask]=max(1.,base.label.eq(c).sum()/max(1,mask.sum()))
        training['public_plus_camera']=(tr,weights)
    for source,(tr,weights) in training.items():
        for cls in (RandomForestClassifier,ExtraTreesClassifier):
            name=source+'_'+cls.__name__; model=cls(n_estimators=180,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=-1)
            model.fit(tr[RAW],tr.label,sample_weight=weights); candidates[name]={'model':model,'columns':RAW,'mode':'raw','name':name}
    results={}
    for name,obj in candidates.items():
        results[name]=evaluate(obj['model'],parts['val']); print(name,results[name]['filtered']['recall'],flush=True)
    # Avoid selecting a model that sacrifices lying or sitting to inflate overall accuracy.
    def rank(name):
        r=results[name]['filtered']; return (min(r['recall'].values()),r['balanced_accuracy'],results[name]['raw']['balanced_accuracy'])
    best=max(results,key=rank); obj=candidates[best]
    result={'selected':best,'selection':'highest minimum class recall on camera validation, then balanced accuracy; unknown counted as incorrect','validation':results,'camera_test':evaluate(obj['model'],parts['test']),'limitations':'Frame-level conditional on successful feature extraction; separate sessions not necessarily separate subjects. Live smoothing not included. If old test used for tuning, record fresh sessions. Not pain validation.'}
    Path('models').mkdir(exist_ok=True); joblib.dump(obj,'models/posture_v13.joblib'); Path('models/posture_v13_metrics.json').write_text(json.dumps(result,indent=2)); print('Selected',best,'test',result['camera_test'])
if __name__=='__main__': main()
