"""Export original validation recordings separately; do not upload as training rows."""
import json
from pathlib import Path
import pandas as pd

def main():
    df=pd.read_csv('data/features.csv'); cols=[c for c in df if c.startswith('j')]
    if set(df.split)=={'grouped'}:
        from sklearn.model_selection import GroupShuffleSplit
        i,j=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(df,groups=df.group)); tr,te=df.iloc[i],df.iloc[j]
    else: tr,te=df[df.split=='train'],df[df.split=='valid']
    if tr.empty or te.empty or set(tr.group)&set(te.group): raise SystemExit('Invalid train/validation recording split')
    rows=[]
    for r in te.itertuples(index=False):
        vals={c:round(float(getattr(r,c)),3) for c in cols}
        rows.append({'prompt':'Classify the observable posture from these normalized pose features. Return posture, pain_status and medical_cause as JSON. '+json.dumps(vals,separators=(',',':')),'completion':json.dumps({'posture':r.label,'pain_status':'undetermined','medical_cause':'undetermined'})})
    Path('adaption').mkdir(exist_ok=True); pd.DataFrame(rows).to_csv('adaption/heldout.csv',index=False)
    print('Training rows:',len(tr),'Held-out rows:',len(te)); print('Keep adaption/heldout.csv OUT of training. Original data is one participant.')
if __name__=='__main__': main()
