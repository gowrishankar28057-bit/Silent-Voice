"""Check actual labels and sample images from the existing POLAR archive locally."""
import argparse,random,zipfile
from pathlib import Path
import cv2,numpy as np,pandas as pd
from posture_v7 import LABELS

def main():
    p=argparse.ArgumentParser(); p.add_argument('--zip',default='data/POLAR.zip'); p.add_argument('--csv',default='data/polar_features.csv'); a=p.parse_args()
    df=pd.read_csv(a.csv); print(df.groupby(['split','label']).size().to_string())
    with zipfile.ZipFile(a.zip) as z:
        configs=[n for n in z.namelist() if n.lower().endswith('dataset.yaml')]
        for n in configs[:2]: print(n,'\n',z.read(n).decode('utf-8-sig'))
        rng=random.Random(42); out=Path('output'); out.mkdir(exist_ok=True)
        for label in LABELS:
            sample=df[(df.label==label)&(df.split=='train')].image.drop_duplicates().tolist(); rng.shuffle(sample); sample=sample[:12]
            sheet=np.full((3*200,4*250,3),25,np.uint8)
            for i,name in enumerate(sample):
                f=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
                if f is None: continue
                h,w=f.shape[:2]; k=min(240/w,170/h); f=cv2.resize(f,(max(1,int(w*k)),max(1,int(h*k))))
                x=(i%4)*250+5; y=(i//4)*200+5
                sheet[y:y+f.shape[0],x:x+f.shape[1]]=f
                cv2.putText(sheet,f'{label} | {i+1}',(x,y+187),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1,cv2.LINE_AA)
            path=out/f'audit_{label}.jpg'; cv2.imwrite(str(path),sheet); print(path)
    print('Inspect these sheets locally; if labels are systematically wrong, do not train until corrected.')
if __name__=='__main__': main()
