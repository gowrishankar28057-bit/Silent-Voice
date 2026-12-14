"""Inspect large Adaption exports without loading the entire file into memory."""
import argparse, collections, json, re
import pandas as pd
from posture_v7 import RAW, LABELS
KEYS=set(RAW)

def objects(s):
    for m in re.finditer(r'\{[^{}]*\}', str(s), re.S):
        try:
            x=json.loads(m.group())
            if isinstance(x,dict): yield x
        except ValueError: pass

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',default='adaption/pose_features_to_posture.csv'); a=p.parse_args()
    counts=collections.Counter(); labels=collections.Counter(); sources=collections.Counter()
    for chunk in pd.read_csv(a.csv,chunksize=500):
        for r in chunk.to_dict('records'):
            counts['total']+=1
            source=r.get('expand_row_source'); source='original_or_unspecified' if pd.isna(source) else str(source); sources[source]+=1
            prompt=r.get('enhanced_prompt'); prompt=r.get('prompt') if pd.isna(prompt) or not str(prompt).strip() else prompt
            comp=r.get('enhanced_completion'); comp=r.get('completion') if pd.isna(comp) or not str(comp).strip() else comp
            f=next((x for x in objects(prompt) if 'j0_x' in x),None)
            if f is None: counts['no_parseable_pose_object']+=1; continue
            if set(f)!=KEYS: counts['wrong_feature_keys']+=1; continue
            counts['exact_feature_keys']+=1
            label=next((x.get('posture') for x in objects(comp) if 'posture' in x),None)
            label=str(label).strip().lower(); labels[label]+=1
            if label not in LABELS: counts['invalid_label']+=1
    print(json.dumps({'counts':counts,'sources':sources,'labels_for_exact_feature_keys':labels},indent=2))
    print('Matching keys alone do not establish correct normalization, provenance or labels. This script does not merge any data.')

if __name__=='__main__': main()
