"""Reuse processed POLAR features. Select on validation, not test. No overwrite of V1/V6."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import confusion_matrix,classification_report,balanced_accuracy_score
from posture_v7 import RAW,LABELS,transform,decide

def report(y,p):
    y=np.asarray(y); p=np.asarray(p); known=p!='unknown'
    cm=confusion_matrix(y,p,labels=LABELS+['unknown'])[:3]
    recall={c:float(np.mean(p[y==c]==c)) for c in LABELS}
    return {'balanced_accuracy_including_rejections':float(np.mean(list(recall.values()))),'recall':recall,'coverage':float(known.mean()),'accuracy_when_accepted':float(np.mean(p[known]==y[known])) if known.any() else None,'confusion_matrix':cm.tolist(),'rows':len(y),'row_labels':LABELS,'column_labels':LABELS+['unknown']}

def predict(model,x,raw):
    probs=model.predict_proba(x); order=np.argsort(probs,axis=1); i=order[:,-1]; score=probs[np.arange(len(i)),i]; margin=score-probs[np.arange(len(i)),order[:,-2]]; labels=model.classes_[i]
    hybrid=[decide(f,l,float(s),float(m))[0] for f,l,s,m in zip(raw[RAW].to_numpy(),labels,score,margin)]
    return labels,hybrid

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',default='data/polar_features.csv'); a=p.parse_args()
    df=pd.read_csv(a.csv); df=df[df.label.isin(LABELS)].copy(); df=df.dropna(subset=RAW); df=df[np.isfinite(df[RAW]).all(axis=1)]
    parts={s:df[df.split==s].reset_index(drop=True) for s in ('train','val','test')}
    for s,d in parts.items():
        print(s,d.label.value_counts().to_dict(),flush=True)
        if set(d.label)!=set(LABELS): raise SystemExit(f'{s} missing a class; regenerate POLAR features')
    if 'image' in df:
        for s,t in [('train','val'),('train','test'),('val','test')]:
            if set(parts[s].image)&set(parts[t].image): raise SystemExit('Duplicate image paths across splits')
    results={}; models={}; best=None
    for mode in ('raw','geometry','combined'):
        X=transform(parts['train'],mode); V=transform(parts['val'],mode)
        for name,cls in [('rf',RandomForestClassifier),('extra',ExtraTreesClassifier)]:
            key=name+'_'+mode; model=cls(n_estimators=180,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=-1)
            model.fit(X,parts['train'].label); rp,hp=predict(model,V,parts['val']); r=report(parts['val'].label,hp); results[key]={'raw':report(parts['val'].label,rp),'hybrid':r}; models[key]=(model,mode)
            rank=(r['balanced_accuracy_including_rejections'],min(r['recall'].values()),r['coverage'])
            if best is None or rank>best[0]: best=(rank,key)
            print(key, 'validation hybrid',round(rank[0],3), 'recall',r['recall'],flush=True)
    key=best[1]; model,mode=models[key]; te=parts['test']; rp,hp=predict(model,transform(te,mode),te)
    out={'selected':key,'validation_candidates':results,'selected_test_raw':report(te.label,rp),'selected_test_hybrid':report(te.label,hp)}
    for path in ('models/posture.joblib','models/posture_polar.joblib'):
        if Path(path).exists():
            try:
                old=joblib.load(path); out[Path(path).stem+'_test_raw']=report(te.label,old['model'].predict(te[old['columns']]))
            except Exception as e: print('Could not evaluate',path,type(e).__name__)
    Path('models').mkdir(exist_ok=True); joblib.dump({'model':model,'columns':RAW,'mode':mode,'name':key},'models/posture_v7.joblib'); Path('models/posture_v7_metrics.json').write_text(json.dumps(out,indent=2)); print(json.dumps({k:v for k,v in out.items() if k!='validation_candidates'},indent=2)); print('Saved models/posture_v7.joblib')
if __name__=='__main__': main()
