"""Train a separate posture-conditioned novelty model on the existing CSV."""
from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

def main():
    df=pd.read_csv('data/features.csv'); cols=[c for c in df if c.startswith('j')]
    if not cols or 'split' not in df: raise SystemExit('Expected original V1 features.csv.')
    tr=df[df.split=='train']; te=df[df.split=='valid']; models={}; stats={}
    if tr.empty or te.empty or set(tr.group)&set(te.group): raise SystemExit('Need independent original training and validation recordings.')
    for label,g in tr.groupby('label'):
        if len(g)<25: continue
        m=IsolationForest(n_estimators=150,contamination=.05,random_state=42,n_jobs=-1).fit(g[cols]); models[label]=m
        test=te[te.label==label]; stats[label]={'training_rows':len(g),'heldout_rows':len(test),'heldout_flag_rate':float((m.predict(test[cols])==-1).mean()) if len(test) else None}
    if not models: raise SystemExit('No classes with enough rows.')
    Path('models').mkdir(exist_ok=True); joblib.dump({'models':models,'columns':cols},'models/novelty.joblib'); Path('models/novelty_metrics.json').write_text(json.dumps(stats,indent=2)); print(json.dumps(stats,indent=2)); print('Novelty is deviation from dataset, not pain or clinical validation.')
if __name__=='__main__': main()
