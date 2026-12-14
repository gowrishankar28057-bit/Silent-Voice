"""Extract local causal sequences from approved synthetic clips, without retaining frames."""
from .runtime import resolve
from .posed import *
from .paired import load_change
import random

store=Path("cache/temporal")
out=Path("reports/temporal")
out.mkdir(exist_ok=True,parents=True)
def plan():
    old={Path(x['path']).stem[:10] for x in json.loads(Path("reports/syn_selection.json").read_text())}
    files=json.loads(Path("reports/video_index.json").read_text())
    data=[]
    rng=random.Random(1723)
    for label in [0,1]:
        subset=[x for x in files if Path(x["path"]).stem[:10] not in old and int("_Pain_" in x["path"])==label]
        rng.shuffle(subset)
        for i,f in enumerate(subset):
            data.append((f["lfs"]["oid"],label,"test" if i<5 else "val" if i<9 else "train"))
    assert len(data)==37 and len(set(x[0] for x in data))==37
    return data

def encode(frame,net,d):
    patch,status,q=crop(resize(frame),d)
    if patch is None:return None
    z=feature(net,patch)[0].cpu().numpy()
    return z/np.linalg.norm(z),q

def vector(score,base,z,q):
    return [float(score(base,z)),max(0.,1-float(base@z)),float(q)]

def main():
    resolve("cuda")
    net=encoder().cuda()
    d=detector()
    score=load_change()
    stats=Counter()
    for sha,y,split in plan():
        p=store/(sha+".mp4")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        cap=cv2.VideoCapture(str(p))
        assert cap.get(5)==24
        n=int(cap.get(7))
        frames={}
        for i in range(n):
            ok,im=cap.read()
            if not ok:break
            if i in (0,3,6,9) or (i>=n-46 and (n-1-i)%3==0):
                frames[i]=encode(im,net,d)
        cap.release()
        idx=[0,3,6,9]+list(range(n-46,n,3))
        if any(frames.get(i) is None for i in idx):
            stats[f"{split}/{y}/excluded"]+=1
            continue
        base=np.mean([frames[i][0] for i in idx[:4]],axis=0)
        base/=np.linalg.norm(base)
        x=np.array([vector(score,base,*frames[i]) for i in idx[4:]],dtype=np.float32)
        assert x.shape==(16,3) and np.isfinite(x).all()
        np.save(store/(sha+".npy"),x)
        stats[f"{split}/{y}/eligible"]+=1
    print(stats)
    (out/"video_coverage.json").write_text(json.dumps(stats,indent=2))
if __name__=="__main__":main()
