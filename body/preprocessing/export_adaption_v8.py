"""Balanced instruction export from genuine POLAR training rows only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from posture_v7 import RAW, LABELS


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csv', default='data/polar_features.csv')
    p.add_argument('--per-class', type=int, default=1000)
    a=p.parse_args()
    if a.per_class<1: p.error('--per-class must be positive')
    df=pd.read_csv(a.csv)
    tr=df.loc[(df.split=='train') & df.label.isin(LABELS), RAW+['label']].copy()
    tr[RAW]=tr[RAW].apply(pd.to_numeric, errors='coerce')
    tr=tr[np.isfinite(tr[RAW]).all(axis=1)]
    # Exclude identical feature vectors found in validation or test (including rounded export precision).
    tr[RAW]=tr[RAW].round(3)
    other=df.loc[df.split.isin(['val','test']), RAW].apply(pd.to_numeric, errors='coerce').round(3)
    hold=set(map(tuple,other.to_numpy()))
    tr=tr.loc[[tuple(row) not in hold for row in tr[RAW].to_numpy()]]
    # Do not choose between conflicting labels on exactly identical feature vectors.
    tr=tr.drop_duplicates(RAW+['label']); tr=tr.loc[~tr.duplicated(RAW,keep=False)]
    counts=tr.label.value_counts().to_dict()
    n=min(a.per_class, *(counts.get(c,0) for c in LABELS))
    if n==0: raise SystemExit(f'Missing usable class: {counts}')
    rows=[]
    for label in LABELS:
        for _,r in tr[tr.label==label].sample(n=n,random_state=42).iterrows():
            feat={k:float(r[k]) for k in RAW}
            rows.append({'prompt':'Classify the observable posture from these normalized MediaPipe pose features as lying, sitting or standing. Return JSON; pain and medical cause are undetermined. '+json.dumps(feat,separators=(',',':')), 'completion':json.dumps({'posture':label,'pain_status':'undetermined','medical_cause':'undetermined'})})
    out=Path('adaption/posture_balanced_v8.csv'); out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).sample(frac=1,random_state=42).to_csv(out,index=False)
    print('Available genuine train rows:',counts)
    print(f'Exported {len(rows)} rows ({n} per class) to {out}')
    print('Check dataset rights before any cloud upload. No held-out examples or synthetic labels exported.')

if __name__=='__main__': main()
