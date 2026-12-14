from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, balanced_accuracy_score, confusion_matrix


def train(df):
    cols=[c for c in df.columns if c.startswith('j')]
    if set(df.split)=={'grouped'}:
        i,j=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(df,groups=df.group))
        tr,te=df.iloc[i],df.iloc[j]
    else:
        tr,te=df[df.split=='train'],df[df.split=='valid']
    if len(tr)==0 or len(te)==0 or tr.label.nunique()<2 or set(tr.label)!=set(te.label):
        raise ValueError('Train and held-out data must contain the same two or more classes. Inspect preprocessing counts.')
    assert not set(tr.group)&set(te.group)
    model=RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight='balanced_subsample',random_state=42,n_jobs=-1)
    model.fit(tr[cols],tr.label)
    pred=model.predict(te[cols]); labels=list(model.classes_)
    report={'balanced_accuracy':balanced_accuracy_score(te.label,pred),'classification_report':classification_report(te.label,pred,output_dict=True,zero_division=0),'labels':labels,'confusion_matrix':confusion_matrix(te.label,pred,labels=labels).tolist(),'train_rows':len(tr),'heldout_rows':len(te)}
    Path('models').mkdir(exist_ok=True); joblib.dump({'model':model,'columns':cols},'models/posture.joblib')
    Path('models/metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
    # Text-only instruction examples derived from training labels (not pain labels).
    # Review rights before upload; do not upload restricted data or held-out rows.
    records=[]
    for r in tr.itertuples(index=False):
        vals={c:round(float(getattr(r,c)),3) for c in cols}
        records.append({'prompt':'Classify the observable posture from these normalized pose features. Return posture, pain_status and medical_cause as JSON. '+json.dumps(vals,separators=(',',':')),'completion':json.dumps({'posture':r.label,'pain_status':'undetermined','medical_cause':'undetermined'})})
    Path('adaption').mkdir(exist_ok=True); pd.DataFrame(records).to_csv('adaption/train.csv',index=False)
    return report

if __name__=='__main__': train(pd.read_csv('data/features.csv'))
