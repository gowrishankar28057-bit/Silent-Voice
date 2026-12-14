import argparse
from pathlib import Path
import cv2
import pandas as pd
from features import make_detector, extract, NAMES

p=argparse.ArgumentParser()
p.add_argument('--manifest', help='CSV: image,label,subject_id (paths relative to CSV)')
a=p.parse_args()
rows=[]; attempted=0

def add(det, frame, label, group, split):
    global attempted
    attempted+=1
    f,_=extract(det,frame)
    if f is not None:
        rows.append(dict(zip(NAMES,f),label=label,group=group,split=split))

with make_detector() as det:
    if a.manifest:
        manifest=Path(a.manifest)
        for r in pd.read_csv(manifest,dtype={'subject_id':str}).itertuples(index=False):
            frame=cv2.imread(str(manifest.parent / r.image))
            if frame is None: raise ValueError(f'Cannot read {r.image}')
            add(det,frame,r.label,r.subject_id,'grouped')
    else:
        classes={'stand':'standing','sit':'sitting','lie':'lying'}
        for split in ('train','valid'):
            for video in sorted(Path('data/demo',split).glob('*.mp4')):
                print(video,flush=True)
                ann=pd.read_csv(video.parent/'labels'/f'{video.stem}.csv')
                cap=cv2.VideoCapture(str(video)); fps=cap.get(cv2.CAP_PROP_FPS)
                if fps<=0: raise ValueError(f'Cannot open {video}')
                try:
                    for r in ann.itertuples(index=False):
                        label=classes.get(str(r.action).strip().lower())
                        if not label: continue
                        # Dataset uses integer-second inclusive intervals. Sample inside each second.
                        for sec in range(int(r.start_time),int(r.end_time)+1):
                            for offset in (.25,.75):
                                cap.set(cv2.CAP_PROP_POS_MSEC,(sec+offset)*1000)
                                ok,frame=cap.read()
                                if ok: add(det,frame,label,video.stem,split)
                finally: cap.release()
if not rows: raise SystemExit('No usable rows. Check paths and pose visibility.')
Path('data').mkdir(exist_ok=True)
df=pd.DataFrame(rows); df.to_csv('data/features.csv',index=False)
print(f'Usable {len(df)}/{attempted} attempted samples'); print(df.groupby(['split','label']).size())
