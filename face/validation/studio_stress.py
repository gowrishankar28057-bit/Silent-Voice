"""Fixed synthetic detection stress checks. No webcam recordings or participant output."""
from pathlib import Path
import json,time
import numpy as np
from .studio import Studio,cv2
from .camera import crop
from .posed import resize

def main():
    panel=Studio()
    times=[]
    counts={}
    try:
        for path in sorted(Path('cache/syn').glob('*.jpg'))[:12]:
            im=resize(np.hsplit(cv2.imread(str(path)),2)[0])
            h,w=im.shape[:2]
            blocked=im.copy()
            blocked[h//3:h//2]=0
            for k,frame in [('original',im),('dark',np.uint8(im*.2)),('roll20',cv2.warpAffine(im,cv2.getRotationMatrix2D((w/2,h/2),20,1),(w,h))),('partial_occlusion',blocked),('blank',np.zeros_like(im))]:
                t=time.monotonic()
                mesh=panel.mesh.read(frame)
                passed=mesh is not None and crop(frame,panel.det)[0] is not None
                counts[k]=counts.get(k,0)+int(passed)
                times.append((time.monotonic()-t)*1000)
        print(counts,"median front end ms",round(float(np.median(times)),1))
    finally:panel.mesh.model.close()
if __name__=="__main__":main()
