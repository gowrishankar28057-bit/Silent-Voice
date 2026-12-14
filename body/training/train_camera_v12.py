"""Select on local validation only; evaluate a separate camera session once."""
from pathlib import Path
import argparse,json
import joblib,numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.metrics import confusion_matrix,balanced_accuracy_score
from posture_v7 import RAW,transform
LABELS=['lying','sitting','standing']

def report(pred,d):
    cm=confusion_matrix(d.label,pred,labels=LABELS)
    return {'rows':len(d),'balanced_accuracy':float(balanced_accuracy_score(d.label,pred)), 'recall':dict(zip(LABELS,(cm.diagonal()/cm.sum(1)).tolist())), 'confusion_matrix':cm.tolist()}

def read(path):
    d=pd.read_csv(path); d[RAW]=d[RAW].apply(pd.to_numeric,errors='coerce'); return d[d.label.isin(LABELS)&np.isfinite(d[RAW]).all(axis=1)].copy()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--evaluate-only',action='store_true',help='Compare existing models without fitting new weights'); a=p.parse_args()
    files=list(Path('data/camera_v12').glob('*.csv'))
    if not files: raise SystemExit('Record camera validation and test sessions first; see README.')
    local=pd.concat([read(f) for f in files],ignore_index=True)
    d={s:local[local.split==s] for s in ('train','val','test')}
    for s in ('val','test') if a.evaluate_only else ('train','val','test'):
        counts=d[s].label.value_counts().reindex(LABELS,fill_value=0)
        if counts.min()<10: raise SystemExit(f'{s}: need at least 10 usable frames per class: {counts.to_dict()}')
    if local.groupby('session').split.nunique().max()>1: raise SystemExit('Session overlaps partitions.')
    candidates={}
    for path in ('posture_v11','posture_v7','posture_polar','posture'):
        f=Path('models')/(path+'.joblib')
        if f.exists():
            obj=joblib.load(f)
            if obj.get('mode','raw')=='raw' and list(obj['columns'])==list(RAW): candidates[path]=obj
    if not a.evaluate_only:
        sources=[]
        for path in ('data/pose_features_v11.csv','data/polar_features.csv'):
            if Path(path).exists():
                df=read(path); sources.append(df[df.split=='train'])
        if not sources: raise SystemExit('Prepare V11 or POLAR features first.')
        base=pd.concat(sources).drop_duplicates(subset=RAW+['label'])
        if set(base.label)!=set(LABELS): raise SystemExit('Public training data missing class.')
        tr=pd.concat([base,d['train']],ignore_index=True); weights=np.ones(len(tr))
        # Give local examples substantial but not overwhelming weight, equal within each class.
        for c in LABELS:
            b=base.label.eq(c).sum(); mask=d['train'].label.eq(c).to_numpy(); weights[len(base):][mask]=max(1.,.5*b/max(1,mask.sum()))
        for key,cls in [('camera_rf',RandomForestClassifier),('camera_extra',ExtraTreesClassifier)]:
            m=cls(n_estimators=250,min_samples_leaf=2,random_state=42,n_jobs=-1,class_weight='balanced')
            m.fit(tr[RAW],tr.label,sample_weight=weights); candidates[key]={'model':m,'columns':RAW,'mode':'raw','name':key}
    if not candidates: raise SystemExit('No compatible model files.')
    results={k:report(obj['model'].predict(d['val'][RAW]),d['val']) for k,obj in candidates.items()}
    best=max(results,key=lambda k:(results[k]['balanced_accuracy'],min(results[k]['recall'].values())))
    selected=candidates[best]; result={'selected':best,'validation':results,'selected_camera_test':report(selected['model'].predict(d['test'][RAW]),d['test']),'limitations':'Frame-level evaluation, separate sessions but not necessarily separate people. No clinical pain labels. Tracking failures excluded; report collection counts separately.'}
    Path('models').mkdir(exist_ok=True); joblib.dump(selected,'models/posture_v12.joblib'); Path('models/posture_v12_metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
