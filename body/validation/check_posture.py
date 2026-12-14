"""Compare V1 RF and V5 geometry on existing held-out recordings (not clinical validation)."""
import joblib, pandas as pd, numpy as np
from sklearn.metrics import classification_report, balanced_accuracy_score
from motion_quality import posture_guard

def main():
    df=pd.read_csv('data/features.csv'); te=df[df.split=='valid'].copy()
    if te.empty: raise SystemExit('No original validation split in data/features.csv')
    obj=joblib.load('models/posture.joblib'); model=obj['model']; probs=model.predict_proba(te[obj['columns']]); raw=model.classes_[probs.argmax(axis=1)]; scores=probs.max(axis=1)
    base=np.where(scores>=.7,raw,'unknown'); updated=[]
    for row,label,score in zip(te.to_dict('records'),base,scores):
        pts={i:np.array([row[f'j{i}_{k}']*100 for k in ('x','y','z')]) for i in (11,12,23,24,25,26,27,28) if row[f'j{i}_v']>=.55}
        out=posture_guard(pts,label,float(score))[0]; updated.append('lying' if out=='lying_like' else out)
    for title,pred in [('V1 thresholded RF',base),('V5 frame-level geometry + RF',updated)]:
        print('\n'+title); print('Balanced accuracy:',round(balanced_accuracy_score(te.label,pred),3)); print(classification_report(te.label,pred,zero_division=0)); print(pd.crosstab(te.label,pred,rownames=['True'],colnames=['Predicted']))
    print('Same existing validation recordings; not an independent person test. No live smoothing included.')
if __name__=='__main__': main()
