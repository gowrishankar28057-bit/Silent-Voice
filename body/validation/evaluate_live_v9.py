"""Measure live predictions against user-confirmed reference posture, no video saved."""
import argparse, json, time
from collections import Counter
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('expected', choices=['standing','sitting','lying'])
p.add_argument('--seconds', type=float, default=10)
a=p.parse_args()
if not 2<=a.seconds<=120: p.error('seconds must be between 2 and 120')
path=Path('output/body_latest.json')
input('Keep the expected posture comfortably, with full body visible. Press Enter to start sampling: ')
start=time.time(); end=time.monotonic()+a.seconds; counts=Counter(); last=None
while time.monotonic()<end:
    try:
        row=json.loads(path.read_text(encoding='utf-8')); stamp=float(row['timestamp'])
        if stamp>=start and stamp!=last and 0<=time.time()-stamp<=2:
            label=row.get('posture','unknown'); counts[label if label in ('standing','sitting','lying') else 'unknown']+=1; last=stamp
    except (OSError,ValueError,TypeError,KeyError): pass
    time.sleep(.1)
n=sum(counts.values())
result={'timestamp':time.time(),'expected':a.expected,'samples':n,'counts':dict(counts),'correct_fraction':counts[a.expected]/n if n else None,'unknown_fraction':counts['unknown']/n if n else None,'scope':'one live session; correlated samples, not independent clinical validation'}
print(json.dumps(result,indent=2))
if n:
    path.parent.mkdir(exist_ok=True)
    with (path.parent/'live_validation_v9.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(result)+'\n')
else: print('No fresh predictions. Run live_v9.py in another terminal first.')
